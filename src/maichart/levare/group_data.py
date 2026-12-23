"""Levare v2. Observations of completed events, shared by the loader and sampler.

A row owns facts known *after* the event. The row predicting it is shifted by
one; even the side input for the time token cannot see its target timestamp.
"""
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import time

import numpy as np
import torch

from maichart.composer_v2.codec import explicit_note_atoms
from maichart.composer_v2.motion_writing import contact, EVENT_FIELDS
from maichart.composer_v2.slide_geometry import path_features
from maichart.generation.muri.data import reference_data, REFERENCE_COMMIT
from maichart.generation.muri.parser import _parse_one
from maichart.legacy_hands import LINK_SECONDS
from .author_context import Journal, Sections, STROKES, PATTERNS, WIDTH as AUTHOR_WIDTH
from .cache import read_or_build, cache_path
from .data import LevareDataset, _quality_curve

SCHEMA = 'levare_group_facts_v3'
PARALLEL_SCHEMA = 'levare_group_facts_v4'
AUTHOR_SCHEMA = 'levare_author_facts_v1'
# Local receptive field, independent of musical boundaries. Active routes and
# running history are carried separately for as long as they are relevant.
HISTORY = 8
LANDING_WIDTH = 6
SHAPE = EVENT_FIELDS + ('clockwise', 'counterclockwise', 'distance', 'skip_distance',
                        'same_direction', 'axis_return', 'path_turn', 'path_segments')
TIME = ('seconds_gap', 'beat_gap', 'tempo', 'beat_phase', 'wait', 'duration',
        'speed', 'wait_progress', 'trace_progress')
STATE = ('holding', 'waiting', 'tracing', 'release', 'overlap', 'head_on_trace',
         'passes_pad', 'at_tail', 'pretrace_step', 'pretrace_end', 'route_fraction',
         'same_start', 'chained', 'gap_change', 'gesture_length', 'density',
         'prior_slide_share', 'prior_chord_share', 'prior_sweep_share')
FIELDS = SHAPE + TIME + STATE + tuple('pad_' + str(i) for i in range(1, 9)) + (
    'end_x', 'end_y', 'travel', 'central', 'cw_arc', 'ccw_arc', 'valid')
INDEX = {name: i for i, name in enumerate(FIELDS)}
WIDTH = len(FIELDS)
INTERACTIONS = ('waiting', 'tracing', 'overlap', 'passes_pad', 'at_tail',
                'pretrace_step', 'pretrace_end', 'head_on_trace')
RELATIONS = ('return_in_two', 'ring_continuation', 'turn_back', 'same_key',
             'slide', 'hold', 'touch', 'chord', 'axis_return', 'same_direction')
DYNAMICS = ('seconds_gap', 'beat_gap', 'tempo', 'wait', 'duration', 'distance',
            'wait_progress', 'trace_progress', 'speed', 'skip_distance')
PARALLEL_RELATIONS = ('paired_sweep', 'counter_sweep', 'paired_turn', 'anchored_sweep')
PARALLEL_MOTION = (*PARALLEL_RELATIONS, 'pair_step_low', 'pair_step_high')
# Keep old column positions. Both layouts end in a validity indicator.
PARALLEL_INDEX = {**INDEX, **{name: WIDTH - 1 + i for i, name in enumerate(PARALLEL_MOTION)},
                  'valid': WIDTH - 1 + len(PARALLEL_MOTION)}
PARALLEL_WIDTH = len(PARALLEL_INDEX)
STARTS = (*PATTERNS, *PARALLEL_RELATIONS)


def movement_starts(rows, approved, *, legacy_supervision=False):
    """Teacher-only labels at the FIRST hit of a newly witnessed movement.

    A run needs two steps. An alternation needs two observations per strand.
    These are witnesses, not segment sizes. They may cross a loader cut but
    must never bridge a missing observation or disallowed region. A missing
    witness (-1) is not a negative example.
    """
    evidence = np.column_stack((rows[:, -len(STROKES):][:, :len(PATTERNS)],
                                rows[:, [PARALLEL_INDEX[k] for k in PARALLEL_RELATIONS]])).astype(bool)
    supported = np.asarray(approved, dtype=bool) & rows[:, PARALLEL_INDEX['valid']].astype(bool)
    unknown = np.r_[0, np.cumsum(~supported)]
    starts = np.full(evidence.shape, -1, dtype=np.int8)
    for steps, columns in ((2, (0, *range(len(PATTERNS), len(STARTS)))), (3, (1, 2, 3))):
        if len(rows) <= steps:
            continue
        valid = unknown[steps+1:] == unknown[:-steps-1]
        witnessed = evidence[steps:, columns]
        first = witnessed & ~evidence[steps-1:-1, columns]
        known = valid[:, None]
        if not legacy_supervision:
            # A positive run needs one more observation to tell an opening
            # from a continuation. A missing predecessor is not a boundary.
            previous = np.r_[True, supported[:-steps-1]]
            known = known & (previous[:, None] | ~witnessed)
        starts[:-steps, columns] = np.where(known, first, -1)
    return starts


@dataclass(frozen=True)
class Route:
    begin: float
    trace: float
    end: float
    lane: int
    tail: int
    sequence: tuple
    passages: tuple
    progress: int
    hold: bool
    has_head_star: bool


@dataclass(frozen=True)
class History:
    beat: Fraction | None = None
    second: float = 0.
    key: int = 0
    before: int = 0
    previous_step: int = 0
    gap: float = 0.
    run: int = 0
    routes: tuple = ()
    count: int = 0
    totals: tuple = (0., 0., 0.)
    density: float = 0.
    tap_pair: tuple = ()
    pair_steps: tuple = ()
    journal: Journal | None = None


@lru_cache(maxsize=16384)
def _describe(text, bpm):
    row = np.zeros(WIDTH, dtype=np.float32)
    indices, key = contact(text)
    row[list(indices)] = 1.
    routes = []
    pads = set()
    for atom in explicit_note_atoms(text):
        try:
            markers = _parse_one(atom, 1, 1, 0., 0, bpm, reference_data())
        except (KeyError, ValueError, IndexError, OverflowError):
            # Unknown dialects still have their original token supervision.
            return row, key, (), ()
        for marker in markers:
            if marker['is_mine']:
                continue
            lane = marker['lane']
            slide = marker['type'] in ('slide', 'wifi')
            if not slide or marker['has_head_star']:
                if marker['touch_pad']:
                    pads.add(marker['touch_pad'])
                elif 1 <= lane <= 8:
                    pads.add(f'A{lane}')
                    row[INDEX['pad_1'] + lane - 1] = 1.
            end = marker['end_second']
            if end <= 0 or marker['track_mine']:
                continue
            trace = marker['slide_trace_second'] if slide else 0.
            duration = end - trace
            sequence, passages = [], []
            total_travel = 0.
            if slide:
                keys = marker['slide_segment_keys']
                x = 2 * math.pi * (marker['end_lane'] - 1) / 8
                row[INDEX['end_x']] += math.cos(x)
                row[INDEX['end_y']] += math.sin(x)
                row[INDEX['path_segments']] += len(keys) / 4
                for j, route in enumerate(keys):
                    entry = reference_data()['slides'].get(route)
                    if entry is None:
                        continue
                    groups = entry['judge_sequence']
                    sequence.extend(tuple(group) for group in groups[int(j > 0):])
                    start = marker['slide_segment_shoot_seconds'][j]
                    length = marker['slide_segment_durations'][j]
                    for area in entry['pad_enter_times']:
                        passages.append((area['pad'], start + length * area['t']))
                    geometry = path_features(route)
                    if geometry:
                        total_travel += geometry[0]
                        for name, value in zip(('travel','central','cw_arc','ccw_arc'),
                                               (geometry[0], *geometry[4:7])):
                            row[INDEX[name]] += value
                        row[INDEX['path_turn']] += min(geometry[5], geometry[6])
                if marker['type'] == 'wifi':
                    passages.extend((area['pad'], trace + area['t'] * duration)
                                    for area in marker['wifi_pad_enter_times'])
                row[INDEX['speed']] += math.log1p(total_travel / max(.001, duration))
            row[INDEX['wait']] = max(row[INDEX['wait']], trace)
            row[INDEX['duration']] = max(row[INDEX['duration']], duration)
            routes.append(Route(0., trace, end, lane, marker['end_lane'], tuple(sequence),
                                tuple(passages), int(bool(sequence and marker['has_head_star'])),
                                not slide, bool(slide and marker['has_head_star'])))
    row[INDEX['valid']] = 1.
    return row, key, tuple(routes), tuple(sorted(pads))


def _step(a, b):
    if not a or not b:
        return 0
    return (b - a + 4) % 8 - 4


@lru_cache(maxsize=784)
def _pair_steps(before, after, balanced=False):
    """Match the unordered pads only when the locally shortest link is unique."""
    direct = tuple(_step(a, b) for a, b in zip(before, after))
    crossed = tuple(_step(a, b) for a, b in zip(before, reversed(after)))
    direct_distance, crossed_distance = sum(map(abs, direct)), sum(map(abs, crossed))
    if balanced and direct_distance == crossed_distance:
        # 12,23,34 has both a stationary + two-pad solution and a pair of
        # one-pad moves. Only prefer the latter when the longest jump differs.
        direct_distance, crossed_distance = max(map(abs, direct)), max(map(abs, crossed))
    if direct_distance == crossed_distance:
        return (), after
    steps, ordered = (direct, after) if direct_distance < crossed_distance else (crossed, after[::-1])
    if max(map(abs, steps)) > 2 or not any(steps):
        return (), after
    return steps, ordered


def _paired_motion(row, previous, pads, gap):
    # A final pair can land on a hold or a star. It is not evidence that two
    # moving tap lines continue *through* its occupation.
    landing = bool(row[INDEX['slide']] or row[INDEX['hold']])
    if (len(pads) != 2 or (landing and previous.journal is None)
            or row[INDEX['touch']] or row[INDEX['touch_hold']]
            or not (landing or row[INDEX['tap']])):
        return (), ()
    pair = tuple(int(p[1]) for p in pads)
    if not previous.tap_pair or not 0 < gap <= (LINK_SECONDS if previous.journal is not None else .35):
        return (() if landing else pair), ()
    steps, pair = _pair_steps(previous.tap_pair, pair, previous.journal is not None)
    if not steps:
        return (() if landing else pair), ()
    # Keep the two physical histories together through a turn. Sorting each
    # frame independently aliases convergence and reversal. These are tracks,
    # not a left/right assignment. Preserve the legacy encoding on resume.
    low, high = steps if previous.journal is not None else sorted(steps)
    row[PARALLEL_INDEX['pair_step_low']] = low / 2
    row[PARALLEL_INDEX['pair_step_high']] = high / 2
    prior = previous.pair_steps
    if not prior or not .5 <= gap / previous.gap <= 2.:
        return ((), ()) if landing else (pair, steps)
    if previous.journal is not None and max(map(abs, (*steps, *prior))) > 1:
        # Two lines jumping over buttons still have directed movement, but
        # their intervening pads are not part of a contiguous sweep.
        return ((), ()) if landing else (pair, steps)
    a, b = (p * s for p, s in zip(prior, steps))
    if a > 0 and b > 0:
        row[PARALLEL_INDEX['paired_sweep' if low * high > 0 else 'counter_sweep']] = 1
    elif a < 0 and b < 0:
        row[PARALLEL_INDEX['paired_turn']] = 1
    elif any(p == s == 0 and prior[1-i] * steps[1-i] > 0
             for i, (p, s) in enumerate(zip(prior, steps))):
        row[PARALLEL_INDEX['anchored_sweep']] = 1
    return ((), ()) if landing else (pair, steps)


def observe(previous, point, clock, *, parallel_sweeps=False):
    """One immutable transition. Route progress is evidence, not a hard judgement."""
    second = clock.at(point.beat)
    bpm = float(clock.bpm(point.beat))
    template, key, starts, pads = _describe(point.note_text, bpm)
    if parallel_sweeps:
        row = np.zeros(PARALLEL_WIDTH, dtype=np.float32)
        row[:WIDTH-1], row[-1] = template[:-1], template[-1]
    else:
        row = template.copy()
    gap = max(0., second - previous.second) if previous.beat is not None else 0.
    pair, pair_steps = _paired_motion(row, previous, pads, gap) if parallel_sweeps else ((), ())
    row[INDEX['tempo']] = math.log1p(bpm / 120)
    row[INDEX['seconds_gap']] = math.log1p(10 * gap)
    if previous.beat is not None:
        row[INDEX['beat_gap']] = math.log1p(max(0., float(point.beat - previous.beat)))
    row[INDEX['beat_phase']] = float(point.beat % 1)
    # Keep the distance to the last physical location, but do not teach
    # "continuation" from two isolated taps separated by a musical rest.
    linked = previous.journal is None or 0 < gap <= LINK_SECONDS
    step = _step(previous.key, key)
    before = previous.previous_step
    repeat = bool(linked and key and previous.before == key and previous.key and previous.key != key)
    direction = step * before if linked and abs(step) < 4 and abs(before) < 4 else 0
    row[INDEX['clockwise']] = 0 < step < 4
    row[INDEX['counterclockwise']] = -4 < step < 0
    row[INDEX['distance']] = abs(step) / 4
    row[INDEX['skip_distance']] = abs(_step(previous.before, key)) / 4
    row[INDEX['same_key']] = bool(linked and key and previous.key == key)
    row[INDEX['return_in_two']] = repeat
    row[INDEX['axis_return']] = repeat and abs(step) > 1
    row[INDEX['ring_continuation']] = direction > 0
    row[INDEX['same_direction']] = direction > 0 and step == before
    row[INDEX['turn_back']] = direction < 0
    if previous.gap > 0:
        row[INDEX['gap_change']] = abs(gap - previous.gap) / max(gap, previous.gap)
    run = previous.run + 1 if (repeat or direction > 0) and gap < 2 * previous.gap else 1
    row[INDEX['gesture_length']] = math.log1p(run) / 4

    active = []
    new_star = any(route.has_head_star for route in starts)
    for route in previous.routes:
        elapsed = second - route.begin
        if elapsed > route.end + .2:
            continue
        if (route.end <= elapsed + 1.e-7 and
                (previous.journal is None or previous.second + 1.e-7 < route.begin + route.end)):
            row[INDEX['release']] = 1.
        if route.hold:
            row[INDEX['holding']] += elapsed < route.end - 1.e-7
        else:
            waiting = elapsed < route.trace - 1.e-7
            tracing = not waiting and elapsed < route.end - 1.e-7
            row[INDEX['waiting']] += waiting
            row[INDEX['tracing']] += tracing
            row[INDEX['head_on_trace']] += new_star and tracing
            # Parallel routes are a set. Reordering Simai branches must not
            # erase another branch's terminal hit or change the leading phase.
            if waiting:
                progress = elapsed / max(.001, route.trace)
                row[INDEX['wait_progress']] = max(row[INDEX['wait_progress']], progress)
            if tracing:
                progress = (elapsed - route.trace) / max(.001, route.end - route.trace)
                row[INDEX['trace_progress']] = max(row[INDEX['trace_progress']], progress)
            if any(pad in pads and -.05 <= elapsed - t <= .2 for pad, t in route.passages):
                row[INDEX['passes_pad']] = 1.
            if f'A{route.tail}' in pads and abs(elapsed - route.end) < .05:
                row[INDEX['at_tail']] = 1.
            pos = route.progress
            if waiting and pos < len(route.sequence) and any(p in pads for p in route.sequence[pos]):
                pos += 1
                row[INDEX['pretrace_step']] = 1.
                if pos == len(route.sequence):
                    row[INDEX['pretrace_end']] = 1.
                route = Route(route.begin, route.trace, route.end, route.lane, route.tail,
                              route.sequence, route.passages, pos, False, route.has_head_star)
            if route.sequence:
                row[INDEX['route_fraction']] = max(row[INDEX['route_fraction']], pos / len(route.sequence))
            for new in starts:
                if not new.hold:
                    row[INDEX['same_start']] += new.lane == route.lane
                    row[INDEX['chained']] += new.lane == route.tail and abs(elapsed + new.trace - route.end) < .05
                    row[INDEX['overlap']] += max(elapsed + new.trace, route.trace) < min(elapsed + new.end, route.end) - 1.e-7
        active.append(route)
    for i, new in enumerate(starts):
        if not new.hold:
            for other in starts[:i]:
                if not other.hold and max(new.trace, other.trace) < min(new.end, other.end) - 1.e-7:
                    row[INDEX['overlap']] += 1.
        active.append(Route(second, new.trace, new.end, new.lane, new.tail, new.sequence,
                            new.passages, new.progress, new.hold, new.has_head_star))
    count = previous.count + 1
    totals = tuple(float(value + row[INDEX[name]]) for value, name in
                   zip(previous.totals, ('slide', 'chord', 'ring_continuation')))
    density = previous.density * math.exp(-gap) + 1
    row[INDEX['density']] = math.log1p(density)
    row[INDEX['prior_slide_share']:INDEX['prior_slide_share']+3] = np.asarray(totals) / count
    # Use the same precision for cached rows, streaming and rollback.
    journal = previous.journal
    if journal is not None:
        journal, context = journal.write(second, row, PARALLEL_INDEX, active, key, gap, previous.gap)
        row = np.concatenate((row, np.asarray(context, np.float32)))
    return History(point.beat, second, key, previous.key if linked else 0, step if linked else 0, gap,
                   run, tuple(active), count, totals, density, pair, pair_steps, journal), row.clip(-8, 8).astype(np.float16)


def observations(points, clock, *, parallel_sweeps=False, sections=None):
    state = History(journal=Journal(sections) if sections is not None else None)
    width = PARALLEL_WIDTH if parallel_sweeps else WIDTH
    rows = np.empty((len(points), width + (AUTHOR_WIDTH if sections is not None else 0)), dtype=np.float16)
    for i, point in enumerate(points):
        state, rows[i] = observe(state, point, clock, parallel_sweeps=parallel_sweeps)
    return rows


@lru_cache(maxsize=1)
def contact_exercises():
    """Small ring-geometry exercise ONLY for the hidden-label probe.

    Enumerate local displacement combinations including stationary contacts,
    skipped buttons and ambiguous crossings. No song, author, tempo preference,
    absolute hand or action target is attached to these examples. They are
    never sampled by the generative model or included in validation.
    """
    from itertools import product
    from maichart.event_timing import EventPoint, EventTempo
    from maichart.tempo_clock import TempoClock
    clock = TempoClock([EventTempo(Fraction(0), 120.)], 0.)
    sections = Sections((0., 2.), (0,), (0.,))
    rows = []
    def add(contacts, pause=False):
        # Vary the initial lane and speed independently of either class.
        start = len(rows) % 8
        spacing = Fraction(1 + len(rows) % 3, 8)
        points = [EventPoint((i + (2 if pause and i == 3 else 0)) * spacing,
                             '/'.join(str((n+start)%8 + 1) for n in group))
                  for i, group in enumerate(contacts)]
        rows.append(observations(points, clock, parallel_sweeps=True, sections=sections))
    for a, b, c in product(range(8), repeat=3):
        add(((0,), (a,), (b,), (c,)))
    directions = (*product((-1, 0, 1), repeat=2), (-2, -2), (2, 2))
    for distance in range(1, 5):
        for (a, b), (c, d) in product(directions, repeat=2):
            source = (0, distance)
            mid = (a, distance+b)
            final = (a+c, distance+b+d)
            if any((x-y)%8 == 0 for x,y in (mid, final)):
                continue
            lead = (-a, distance-b)
            if (lead[0]-lead[1])%8 == 0:
                lead = source
            add((lead, source, mid, final))
            add(((distance+2,), source, mid, final))
            add((source, source, mid, final), pause=True)
    return torch.from_numpy(np.stack(rows)).float()


def _pack(rows, *, parallel_sweeps=False):
    # Lossless for binary fields. Store the other columns as half precision.
    binary, scalar = _columns(parallel_sweeps, rows.shape[1] > PARALLEL_WIDTH)
    return dict(binary=np.packbits(rows[:, binary].astype(np.uint8), axis=1),
                scalar=rows[:, scalar].copy())


BINARY = tuple([*range(len(EVENT_FIELDS)), INDEX['clockwise'], INDEX['counterclockwise'],
                INDEX['same_direction'], INDEX['axis_return'], INDEX['release'],
                INDEX['passes_pad'], INDEX['at_tail'], INDEX['pretrace_step'], INDEX['pretrace_end'],
                *range(INDEX['pad_1'], INDEX['pad_8'] + 1), INDEX['valid']])
SCALAR = tuple(i for i in range(WIDTH) if i not in BINARY)


PARALLEL_BINARY = (*BINARY[:-1], *(PARALLEL_INDEX[k] for k in PARALLEL_RELATIONS), PARALLEL_INDEX['valid'])
PARALLEL_SCALAR = tuple(i for i in range(PARALLEL_WIDTH) if i not in PARALLEL_BINARY)


def _columns(parallel_sweeps, author_context=False):
    if author_context:
        return PARALLEL_BINARY, (*PARALLEL_SCALAR, *range(PARALLEL_WIDTH, PARALLEL_WIDTH + AUTHOR_WIDTH))
    return (PARALLEL_BINARY, PARALLEL_SCALAR) if parallel_sweeps else (BINARY, SCALAR)


def _unpack(values, *, parallel_sweeps=False, author_context=False):
    binary, scalar = _columns(parallel_sweeps, author_context)
    rows = np.empty((len(values['scalar']), len(binary) + len(scalar)), dtype=np.float16)
    rows[:, binary] = np.unpackbits(values['binary'], axis=1, count=len(binary))
    rows[:, scalar] = values['scalar']
    return rows


def _landing_table(facts, times):
    # These fields describe the timestamp and *previous* open occupations.
    # Do not use any field computed from the new layout, path or duration.
    values = np.zeros((len(times), LANDING_WIDTH), dtype=np.float32)
    values[:-1, 0] = times[1:, 0]
    fields = ('seconds_gap', 'tempo', 'holding', 'waiting', 'tracing')
    values[:-1, 1:] = facts[HISTORY:, [INDEX[k] for k in fields]]
    return values


def _arrival_at(state, beat, clock):
    second = clock.at(beat)
    gap = max(0., second - state.second) if state.beat is not None else 0.
    counts = [0, 0, 0]
    for route in state.routes:
        elapsed = second - route.begin
        if elapsed < route.end - 1.e-7:
            counts[0 if route.hold else 1 if elapsed < route.trace - 1.e-7 else 2] += 1
    # Match the packed observation precision. Keep absolute beats in fp32.
    fields = [math.log1p(10 * gap), math.log1p(clock.bpm(beat) / 120), *counts]
    return [float(beat), *np.asarray(fields, np.float32).clip(-8, 8).astype(np.float16).tolist()]


def group_item(rows, begin, end, clock, cursor, points, item, codec, *, supervise=True):
    length = end - begin
    start = max(0, begin - HISTORY)
    # One additional query after the last event for EOS or the next event.
    width = rows.shape[1] if isinstance(rows, np.ndarray) else len(rows[0])
    facts = np.zeros((HISTORY + length, width), dtype=np.float32)
    if end > start:
        facts[HISTORY - (begin - start):] = rows[start:end]
    beats = [cursor, *(p.beat for p in points[begin:end])]
    times = np.asarray([[float(beat), math.log1p(clock.bpm(beat) / 120)] for beat in beats], np.float32)
    ids = item['input_ids'].numpy()
    tgt = int(np.flatnonzero(ids == codec.tgt_id)[0])
    query = np.zeros(len(ids), dtype=np.int64)
    query[tgt:] = 1 + np.cumsum(ids[tgt:] == codec.event_end_id)
    if supervise:
        weights = np.zeros(length + 1, np.float32)
        item['levare_group_weight'] = torch.from_numpy(weights)
    if length and supervise:
        # End-of-group labels belong to their completed event and respect
        # region weights. A truncated final input still has its final label.
        labels = item['labels'].numpy()
        at = np.flatnonzero(labels == codec.event_end_id)
        if len(at) != length:
            raise ValueError('Levare v2 配置组与实际目标事件数量不一致')
        # A region can train rhythm while excluding layout. Respect the more
        # restrictive component for all joint movement targets.
        first = np.flatnonzero(labels == codec.at_id)
        weights[:-1] = np.minimum.reduceat(item['token_weights'].numpy()[:at[-1] + 1], first)
    if width > PARALLEL_WIDTH:
        item['levare_author'] = torch.from_numpy(facts[HISTORY-1:, PARALLEL_WIDTH:])
        facts = facts[:, :PARALLEL_WIDTH]
        if length:
            item['levare_landing'] = torch.from_numpy(_landing_table(facts, times))
            # Odd addresses prepare the next time, even ones use that time
            # after the actual F: token. END_EVENT prepares the next decision.
            query[tgt:] += np.cumsum(np.isin(ids[tgt:], tuple(codec.phases)))
        if length and supervise:
            # Reuse the actual encoded material after [PHASE], F:. Chord
            # order and equivalent durations (e.g. [2:1] and [4:2]) must
            # not turn an identical copy into a negative review example.
            seen = {}
            material = []
            starts = np.flatnonzero(labels == codec.phase_id) + 2
            for left, right in zip(starts, at, strict=True):
                key = labels[left:right].tobytes()
                material.append(seen.setdefault(key, len(seen) + 1))
            item['levare_material_ids'] = torch.tensor(material, dtype=torch.long)
    item.update(levare_group_facts=torch.from_numpy(facts), levare_group_clock=torch.from_numpy(times),
                levare_group_index=torch.from_numpy(query))


class LevareV2Dataset(LevareDataset):
    transitions = False
    token_only = False
    parallel_sweeps = False
    author_context = False
    reprise = False
    phrasing = False
    motion_reprise = False
    interval = False
    response = False
    partner = False
    alignment = False

    def __init__(self, *args, parallel_sweeps=False, author_context=False, preparation=False,
                 reprise=False, phrasing=False, motion_reprise=False, interval=False, response=False,
                 partner=False, alignment=False, legacy_supervision=False, token_only=False,
                 transitions=False, **kwargs):
        self.transitions = transitions and not token_only
        self.token_only = token_only
        if token_only:
            kwargs['full_sources_only'] = True
        self.legacy_supervision = legacy_supervision
        if (reprise or phrasing) and not author_context:
            raise ValueError('乐句呼应与采音学习需要 Levare v2 的成稿记忆')
        self.reprise = reprise
        if motion_reprise and not reprise:
            raise ValueError('相对走向需要先启用乐句呼应')
        self.motion_reprise = motion_reprise
        self.phrasing = phrasing
        if interval and not phrasing:
            raise ValueError('落音间隔预判需要采音与动作衔接')
        self.interval = interval
        if response and not reprise:
            raise ValueError('节奏与时长呼应需要先启用乐句呼应')
        self.response = response or interval and reprise
        if partner and not (motion_reprise and self.response):
            raise ValueError('双押配对需要相对走向和节奏呼应')
        self.partner = partner
        if alignment and not partner:
            raise ValueError('整组走向需要启用双押配对')
        self.alignment = alignment
        if preparation and not author_context:
            raise ValueError('局部压力与铺垫学习需要 Levare v2 成稿记忆')
        self.preparation = preparation
        if author_context and not parallel_sweeps:
            raise ValueError('分段成稿记忆需要并行扫键记录')
        self.author_context = author_context
        self.parallel_sweeps = parallel_sweeps
        super().__init__(*args, **kwargs)
        # Deterministically sample both short and dense charts before workers
        # start. This also warms the very same file and memory caches.
        unique = {(song.chart_sha256 or str(song.source_path), song.difficulty): song
                  for song in self.songs}
        ordered = sorted(unique.values(), key=lambda song: len(song.points))
        # Read-only evaluation attaches audio AFTER constructing the dataset.
        # Do not inspect missing audio or publish caches on that route.
        count = min(len(ordered), 32) if kwargs.get('prepare', True) else 0
        selected = np.linspace(0, len(ordered)-1, count, dtype=int)
        self._group_builds = 0
        self._size_sample = []
        started = time.perf_counter()
        for i in selected:
            self._facts(ordered[i])
        seconds = time.perf_counter() - started
        binary, scalar = _columns(self.parallel_sweeps, self.author_context)
        row_bytes = (len(binary)+7)//8 + 2 * len(scalar)
        if self._size_sample:
            stored, events = map(sum, zip(*self._size_sample))
            row_bytes = max(0., (stored - 512 * len(self._size_sample)) / max(1, events))
        del self._size_sample
        self.audit['configuration_groups'] = dict(
            schema=self.group_schema, charts=len(ordered), sampled=len(selected), built=self._group_builds,
            seconds=round(seconds, 4), cache_hits=len(selected) - self._group_builds,
            estimated_seconds=round(seconds * len(ordered) / max(1, len(selected)), 2),
            estimated_bytes=round(sum(512 + len(song.points)*row_bytes for song in ordered)),
            history_events=HISTORY, full_judge_on_training_path=False)

    def reader_examples(self, *, with_starts=False):
        """Bounded sample of training events, respecting region approval."""
        pieces = []
        openings = []
        charts = {}
        for song in self.songs:
            identity = song.chart_sha256 or str(song.source_path), song.difficulty
            if song.learning_role == 'full':
                charts.setdefault(identity, song)
        selected = list(charts.values())
        if len(selected) > 32:
            selected.sort(key=lambda s: len(s.points))
            selected = [selected[i] for i in np.linspace(0, len(selected)-1, 32, dtype=int)]
        for song in selected:
            seconds = song.clock.at_floats([float(point.beat) for point in song.points])
            approved = _quality_curve(song, seconds) > 0
            rows = self._facts(song)
            eligible = np.flatnonzero(approved & (rows[:, :PARALLEL_WIDTH][:, -1] > 0))
            if len(eligible):
                indices = np.linspace(0, len(eligible)-1, min(len(eligible), 512), dtype=int)
                # Subsample endpoints, never join distant events or cross an
                # excluded region when learning a continuation from its prefix.
                at = eligible[indices, None] + np.arange(-HISTORY, 1)
                visible = (at >= 0) & approved[at.clip(min=0)]
                visible = np.logical_and.accumulate(visible[:, ::-1], axis=1)[:, ::-1]
                pieces.append(rows[at.clip(min=0)] * visible[..., None])
                if with_starts:
                    openings.append(movement_starts(rows, approved, legacy_supervision=self.legacy_supervision)[eligible[indices]])
        examples = torch.from_numpy(np.concatenate(pieces)).float() if pieces else None
        if with_starts:
            return examples, (torch.from_numpy(np.concatenate(openings)) if openings else None)
        return examples

    @property
    def group_schema(self):
        if self.author_context:
            return AUTHOR_SCHEMA
        return PARALLEL_SCHEMA if self.parallel_sweeps else SCHEMA

    def stream_music(self, song):
        evidence = super().stream_music(song)
        if self.phrasing and 'levare_pulse' not in evidence:
            from .phrasing import listen
            evidence['levare_pulse'], evidence['levare_pulse_beats'] = listen(song, getattr(self, 'cache_dir', None))
        return evidence

    def _preparation_examples(self, song, facts, starts, times, queries):
        from .pressure import RESPONSE, TARGET_WIDTH, VERSION, targets
        identity = (self.evidence_version, self.group_schema, REFERENCE_COMMIT, song.chart_sha256,
                    song.difficulty, song.audio.identity, tuple(song.clock.beats), tuple(song.clock.bpms),
                    float(song.clock.seconds[0]), song.quality, song.learning_role)
        if not song.chart_sha256 or not song.audio.identity.get('audio_sha256'):
            identity = None

        def build():
            table, replies = targets(song, facts, starts, times, queries, _quality_curve)
            return dict(pressure=table, responses=replies)

        def valid(arrays):
            return all(arrays[name].shape == shape and arrays[name].dtype == np.float32
                       and np.isfinite(arrays[name]).all() and (arrays[name][:, -1] >= 0).all()
                       for name, shape in [('pressure', (len(queries), TARGET_WIDTH)),
                                           ('responses', (len(times), len(RESPONSE) + 1))])
        return read_or_build(self.cache_dir, VERSION, identity, build, valid, compress=True)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if not self.token_only and self.author_context and 'levare_group_weight' in item:
            # Derive targets once per approved chart, never from the limited
            # slice. They are intentionally absent from build_stream(), which
            # is also used for real generation and review of proposed edits.
            slot, begin = self.windows[index]
            if not hasattr(self, '_start_targets'):
                self._start_targets = OrderedDict()
            if slot not in self._start_targets:
                song = self.songs[slot]
                times = song.clock.at_floats([float(p.beat) for p in song.points])
                facts = self._facts(song)
                approved = _quality_curve(song, times) > 0
                starts = movement_starts(facts, approved, legacy_supervision=self.legacy_supervision)
                extra = (self._preparation_examples(song, facts, starts, times, item['levare_prep_seconds'].numpy())
                         if self.preparation else None)
                pulse = None
                if self.phrasing:
                    from .phrasing import teacher
                    pulse = teacher(self, song, facts, times, _quality_curve)
                held_out = None
                if self.score_only:
                    from .continuity import markers
                    held_out = markers(song, facts, self.codec, 0, len(song.points), _quality_curve)
                elif self.transitions and getattr(self, 'generated_prefix_views', None) is None:
                    from .transitions import targets
                    held_out = targets(song, facts, self.codec, times, approved)
                # Forecast a gap only if both ends are authorized, even when
                # the previous event belongs to the preceding loader slice.
                intervals = np.r_[False, approved[1:] & approved[:-1]]
                self._start_targets[slot] = (starts, extra, pulse, held_out, intervals)
                if len(self._start_targets) > 64:
                    self._start_targets.popitem(last=False)
            self._start_targets.move_to_end(slot)
            starts, extra, pulse, held_out, intervals = self._start_targets[slot]
            if self.interval and not self.legacy_supervision:
                item['levare_interval_support'] = torch.from_numpy(intervals[begin:self.ranges[index]])
            if self.score_only and held_out is not None:
                item['levare_validation_marks'] = held_out[begin:self.ranges[index]]
            elif self.transitions and held_out is not None:
                from .transitions import attach
                attach(item, held_out[begin:self.ranges[index]], self.codec)
            elif self.transitions and not self.score_only:
                from .transitions import attach, targets
                song = self.songs[slot]
                times = song.clock.at_floats([float(p.beat) for p in song.points])
                attach(item, targets(song, self._facts(song), self.codec, times, _quality_curve(song, times) > 0,
                                     begin=begin, end=self.ranges[index]), self.codec)
            if pulse is not None:
                item['levare_pulse_target'] = pulse
                if self.score_only:
                    item['levare_pulse_chart'] = slot
            item['levare_starts'] = torch.from_numpy(starts[begin:self.ranges[index]])
            if extra is not None:
                item['levare_prep_target'] = torch.from_numpy(extra['pressure'])
                if self.score_only:
                    # A chart has many slices, but only one complete pressure
                    # curve. Identify it across workers without conflating two
                    # distinct authored charts of the same recording.
                    item['levare_pressure_chart'] = slot
                else:
                    response = torch.from_numpy(extra['responses'][begin:self.ranges[index]])
                    # A generated prefix may no longer support the original lead-in.
                    if getattr(self, 'generated_prefix_views', None) is not None:
                        response = torch.zeros_like(response)
                    item['levare_prep_response'] = response
            # A cached hand comparison may corroborate a movement. It never
            # becomes an input, and a link does not prove sweeping vs tapping.
            from maichart.legacy_hands import MISSING, NO_RIVAL
            links = torch.zeros((len(item['levare_group_weight']) - 1, 3))
            if 'memory_targets' in item:
                tags = item['memory_targets'][:, 2]
                links[:, 0] = tags > 0
                links[:, 1] = tags.ne(0)
                links[:, 2] = (item['memory_weights'][:, 2].gt(0) & tags.ne(MISSING) & tags.ne(NO_RIVAL))
            item['levare_gesture_hands'] = links
        return item

    def _prefix(self, clock, points, sections=None):
        # Mutable builder belongs to this dataset, not the shared audio cache.
        # Existing samplers only keep immutable snapshots of their own prefix.
        if getattr(self, '_prefix_clock', None) is not clock or getattr(self, '_sections', None) != sections:
            self._prefix_clock = clock
            self._sections = sections
            self._prefix_keys = []
            self._prefix_states = [History(journal=Journal(sections) if sections is not None else None)]
            self._prefix_rows = []
        keep = 0
        for key, point in zip(self._prefix_keys, points):
            if key != (point.beat, point.note_text):
                break
            keep += 1
        del self._prefix_keys[keep:]
        del self._prefix_states[keep + 1:]
        del self._prefix_rows[keep:]
        for point in points[keep:]:
            state, row = observe(self._prefix_states[-1], point, clock, parallel_sweeps=self.parallel_sweeps)
            self._prefix_keys.append((point.beat, point.note_text))
            self._prefix_states.append(state)
            self._prefix_rows.append(row)
        return self._prefix_states[-1], self._prefix_rows

    def _facts(self, song):
        # Preference candidates are temporary objects. They may share the
        # recording, but never share a chart identity or Python object id.
        def observe_song():
            sections = Sections.from_item(self.stream_music(song)) if self.author_context else None
            return observations(song.points, song.clock, parallel_sweeps=self.parallel_sweeps, sections=sections)
        if not song.chart_sha256 or self.author_context and not song.audio.identity.get('audio_sha256'):
            return observe_song()
        if not hasattr(self, '_group_tables'):
            self._group_tables = OrderedDict()
        key = (song.chart_sha256, song.difficulty, REFERENCE_COMMIT,
               tuple(song.clock.beats), tuple(song.clock.bpms), float(song.clock.seconds[0]))
        if self.author_context:
            key += (self.evidence_version, song.audio.identity['audio_sha256'], len(song.points))
        if key not in self._group_tables:
            n = len(song.points)
            binary_columns, scalar_columns = _columns(self.parallel_sweeps, self.author_context)

            def valid(arrays):
                binary, scalar = arrays.get('binary'), arrays.get('scalar')
                return (binary is not None and scalar is not None and binary.dtype == np.uint8
                        and binary.shape == (n, (len(binary_columns)+7)//8)
                        and scalar.shape == (n, len(scalar_columns)) and scalar.dtype == np.float16
                        and np.isfinite(scalar).all())

            def build():
                self._group_builds += 1
                rows = observe_song()
                return _pack(rows, parallel_sweeps=self.parallel_sweeps)

            data = read_or_build(self.cache_dir, self.group_schema, key, build, valid,
                                 single_writer=True, compress=self.author_context)
            if self.author_context and self.cache_dir and hasattr(self, '_size_sample'):
                try:
                    size = cache_path(self.cache_dir, self.group_schema, key).stat().st_size
                except OSError:
                    pass  # Another process may have cleared its own cache.
                else:
                    self._size_sample.append((size, n))
            self._group_tables[key] = _unpack(data, parallel_sweeps=self.parallel_sweeps, author_context=self.author_context)
            if len(self._group_tables) > 64:
                self._group_tables.popitem(last=False)
        self._group_tables.move_to_end(key)
        return self._group_tables[key]

    def build_stream(self, song, points, cursor, *, target=(), **kwargs):
        if self.token_only:
            kwargs['curve_teacher'] = False
        item = super().build_stream(song, points, cursor, target=target, **kwargs)
        begin = kwargs.get('_prefix_end')
        if begin is not None and points is song.points:
            rows = self._facts(song)
            full = points
        else:
            sections = Sections.from_item(item) if self.author_context else None
            omitted = kwargs.get('history_exclude', ())
            live = item.pop('_active_carry_sources', ())
            committed = [p for p in points if p.beat not in omitted or p.beat in live]
            begin = len(committed)
            full = [*committed, *target]
            if target:
                rows = observations(full, song.clock, parallel_sweeps=self.parallel_sweeps, sections=sections)
            else:
                state, rows = self._prefix(song.clock, committed, sections)
                item['_group_snapshot'] = state
                if not rows:
                    width = PARALLEL_WIDTH if self.parallel_sweeps else WIDTH
                    rows = np.empty((0, width + (AUTHOR_WIDTH if self.author_context else 0)), dtype=np.float16)
        group_item(rows, begin, begin + len(target), song.clock, cursor, full, item, self.codec,
                   supervise=not self.token_only)
        if self.interval and target:
            from .intervals import attach
            attach(item, self.codec, full, begin, cursor)
        if self.reprise:
            from .reprise import prefix, table
            if target:
                # The time decision and its musical read travel together,
                # including row selection, masking and CUDA graph replay.
                lo = max(0, begin-1) if self.response else begin
                evidence = table(self, song, full, rows, lo, begin + len(target))
                if self.response:
                    from . import responses
                    responses.attach(item, self.codec, full, begin, evidence[:, -responses.WIDTH:])
                    evidence = evidence[begin-lo:, :-responses.WIDTH]
                if self.partner:
                    from . import partners
                    fields = partners.columns(self.alignment)
                    partners.attach(item, self.codec, evidence[:, -fields:])
                    evidence = evidence[:, :-fields]
                extra = torch.zeros((len(target) + 1, evidence.shape[-1]))
                extra[:-1] = torch.from_numpy(evidence)
                item['levare_landing'] = torch.cat((item['levare_landing'], extra), -1)
            elif '_group_snapshot' in item:
                item['_reprise_prefix'] = prefix(self, song, full, rows)
        # Never condition the v2 automatic proposal on a future chart curve.
        item['curve_teacher_allowed'] = False
        return item


class StreamingGroups:
    """One preparation per event and a cheap re-rank at its actual timestamp."""

    def __init__(self, snapshot, codec, clock, module, batch, plan, runtime=None, reprise_prefix=None):
        self.codec, self.clock = codec, clock
        self.module, self.batch, self.plan = module, batch, plan
        self.reprise = None
        if hasattr(module, 'reprise'):
            from .reprise import RepriseMemory
            if reprise_prefix is None:
                raise ValueError('乐句呼应缺少当前候选的音乐和成稿记录')
            self.reprise = RepriseMemory(clock, reprise_prefix, motion=hasattr(module, 'motion_reprise'),
                                         partner=hasattr(module, 'partner'), alignment=hasattr(module, 'alignment'),
                                         codec=codec)
        self.snapshots = [snapshot]
        self.rows = [batch['levare_group_facts']]
        self.accelerate = getattr(runtime, 'group_step', None) if module.author_context else None
        delta, prepared = self._prepare(batch)
        self.writes = [delta]
        self.preparations = [prepared]
        self.landings = [None]
        self.ends = [0]
        self.tokens = ()

    def _prepare(self, query):
        if self.accelerate:
            inputs = query['levare_group_facts'], query['levare_group_clock'], query['levare_author']
            fast = self.accelerate(self.module, self.plan, query, inputs, arriving=False)
            if fast is not None:
                return fast[0], fast[1:]
        stage = self.module(query, self.plan)
        return stage['delta'], stage['prepared']

    def _arrive(self, target, i):
        begin = self.ends[-1]
        stamp = tuple(target[begin:i+1])
        old = self.landings[-1]
        if old is not None and old[0] == stamp:
            return
        integer = int(''.join(self.codec.digits[k] for k in stamp[1:-2]))
        beat = integer + self.codec.phases[stamp[-1]]
        facts = self.rows[-1]
        arrival = _arrival_at(self.snapshots[-1], beat, self.clock)
        if self.reprise is not None:
            arrival.extend(self.reprise.at(beat))
        inputs = facts.new_tensor([[arrival]])
        prepared = self.preparations[-1]
        fast = (self.accelerate(self.module, self.plan, self.batch, (facts, inputs, *prepared), arriving=True)
                if self.accelerate else None)
        delta = fast[0] if fast is not None else self.module.arrive_stream(prepared, inputs, self.plan, self.batch, facts)
        self.landings[-1] = (stamp, delta)

    def read(self, target, prefix_length, start):
        # A sampler may rewind its KV cache and read an earlier branch without
        # discarding the shared audio. Compare actual IDs, never just lengths.
        end = self.ends[-1]
        if end > len(target) or self.tokens != tuple(target[:end]):
            while self.ends[-1] and tuple(target[:self.ends[-1]]) != self.tokens[:self.ends[-1]]:
                self.snapshots.pop()
                if self.reprise is not None:
                    self.reprise.pop()
                self.rows.pop()
                self.writes.pop()
                self.preparations.pop()
                self.landings.pop()
                self.ends.pop()
            self.tokens = self.tokens[:self.ends[-1]]
        last = self.landings[-1]
        if last is not None and last[0] != tuple(target[self.ends[-1]:self.ends[-1]+len(last[0])]):
            self.landings[-1] = None
        for i in range(self.ends[-1], len(target)):
            if self.module.author_context and target[i] in self.codec.phases and self.landings[-1] is None:
                self._arrive(target, i)
            if target[i] != self.codec.event_end_id:
                continue
            event, = self.codec.decode_points(target[self.ends[-1]:i+1])
            state, row = observe(self.snapshots[-1], event, self.clock, parallel_sweeps=self.module.parallel_sweeps)
            self.ends.append(i + 1)
            self.tokens = tuple(target[:i+1])
            self.snapshots.append(state)
            if self.reprise is not None:
                self.reprise.append(event.beat, row, event)
            recent = self.rows[-1]
            values = torch.from_numpy(row).to(device=recent.device, dtype=recent.dtype, non_blocking=True)
            facts = torch.cat((recent[:, 1:], values[:recent.size(-1)].view(1, 1, -1)), dim=1)
            self.rows.append(facts)
            stamp = [float(event.beat), math.log1p(self.clock.bpm(event.beat) / 120)]
            query = dict(self.batch, levare_group_facts=facts, levare_group_clock=facts.new_tensor([[stamp]]))
            if state.journal is not None:
                query['levare_author'] = values[PARALLEL_WIDTH:].view(1, 1, -1)
            delta, prepared = self._prepare(query)
            self.preparations.append(prepared)
            self.writes.append(delta)
            self.landings.append(None)
        at = prefix_length - 1
        last = self.landings[-1]
        if start >= at + self.ends[-1] + (len(last[0]) if last else 0):
            delta = last[1] if last else self.writes[-1]
            return delta.expand(-1, prefix_length + len(target) - start, -1)
        pieces = []
        if start < at:
            pieces.append(self.writes[0].new_zeros((1, at-start, self.writes[0].size(2))))
        for low, high, delta, landing in zip(self.ends, self.ends[1:] + [len(target)+1],
                                               self.writes, self.landings):
            split = low + len(landing[0]) if landing else high
            count = at + split - max(at + low, start)
            if count > 0:
                pieces.append(delta.expand(-1, count, -1))
            count = at + high - max(at + split, start)
            if count > 0:
                pieces.append(landing[1].expand(-1, count, -1))
        return torch.cat(pieces, 1)


@torch.no_grad()
def report_groups(points, clock, model, plan, options, *, dataset=None, song=None):
    """Score only the retained chart, excluding failed drafts and retries."""
    enabled = (options.get('intent_mode', 'auto') == 'auto' and options.get('intent_strength', 1.) > 0
               and plan is not None and options.get('group_ready', True))
    result = dict(enabled=enabled, events=len(points), recognized=0, overlapping=0,
                  changes=0, mean_confidence=0.)
    if hasattr(model.levare_group, 'phrasing'):
        result['phrasing'] = dict(enabled=bool(enabled and int(model.levare_group.phrasing.updates) > 0),
                                 forecasts=int(torch.isfinite(plan['pulse_grid']).sum()) if enabled else 0)
        if hasattr(model.levare_group, 'interval'):
            result['phrasing']['interval_enabled'] = bool(enabled and model.levare_group.interval.gain != 0)
    if hasattr(model.levare_group, 'reprise'):
        result['reprise'] = dict(enabled=bool(enabled and torch.count_nonzero(model.levare_group.reprise.slopes)),
                                 replay_mean_peak_bias=0.)
        if hasattr(model.levare_group, 'response'):
            result['reprise']['time_enabled'] = bool(enabled and torch.count_nonzero(model.levare_group.response.gain))
        if hasattr(model.levare_group, 'motion_reprise'):
            result['reprise']['motion_enabled'] = bool(enabled and model.levare_group.motion_reprise.gain != 0)
        if hasattr(model.levare_group, 'partner'):
            result['reprise']['partner_enabled'] = bool(enabled and model.levare_group.partner.gain != 0)
        if hasattr(model.levare_group, 'alignment'):
            result['reprise']['alignment_enabled'] = bool(enabled and model.levare_group.alignment.gain != 0)
    if not enabled or not points:
        return result
    sections = None
    if model.levare_group.author_context:
        sections = Sections.from_music(*(plan[name][0].detach().cpu().numpy() for name in
                                         ('music_seconds', 'section_id', 'repeat', 'repeat_score')))
    observed = observations(points, clock, parallel_sweeps=model.levare_group.parallel_sweeps, sections=sections)
    facts = np.zeros((HISTORY + len(points), observed.shape[1]), dtype=np.float32)
    facts[HISTORY:] = observed
    stamps = [[float(b), math.log1p(clock.bpm(b) / 120)] for b in [0, *(p.beat for p in points)]]
    device = plan['vectors'].device
    query = dict(options, levare_group_facts=torch.from_numpy(facts[:, :PARALLEL_WIDTH])[None].to(device),
                 levare_group_clock=torch.tensor([stamps], device=device))
    if sections is not None:
        query['levare_author'] = torch.from_numpy(facts[HISTORY-1:, PARALLEL_WIDTH:])[None].to(device)
        landing = _landing_table(facts, np.asarray(stamps, np.float32))
        query['levare_landing'] = torch.from_numpy(landing)[None].to(device)
        if hasattr(model.levare_group, 'reprise'):
            from .reprise import table
            # Re-read the retained chart. This diagnostic describes a soft
            # score on replay, not the number of sampling decisions changed.
            data = table(dataset, song, points, observed, 0, len(points))
            if hasattr(model.levare_group, 'response'):
                from . import responses
                data = data[:, :-responses.WIDTH]
            if hasattr(model.levare_group, 'partner'):
                from . import partners
                data = data[:, :-partners.columns(hasattr(model.levare_group, 'alignment'))]
            x = torch.from_numpy(data).to(device=device, dtype=torch.float32)
            bias = model.levare_group.reprise_bias(x) * float(options.get('intent_strength', 1.))
            if hasattr(model.levare_group, 'motion_reprise'):
                result['reprise']['replay_mean_motion_bias'] = float(bias[:, :8].abs().amax(-1).mean())
            result['reprise']['replay_mean_peak_bias'] = float(bias.abs().amax(-1).mean())
            extra = torch.nn.functional.pad(x, (0, 0, 0, 1))[None]
            query['levare_landing'] = torch.cat((query['levare_landing'], extra), -1)
    groups = model.levare_group(query, plan)
    confidence = groups['confidence'][0, :-1]
    # Soft slot activations can all be near 0.5 during a short fine-tune.
    # Compare the predicted movement with the observable event instead of
    # counting every slightly positive slot as another independent gesture.
    actual = query['levare_group_facts'][0, HISTORY:]
    strokes = query['levare_author'][0, 1:, -len(STROKES):] if sections is not None else None
    matched, eligible = model.levare_group.masked_recognition(actual, strokes=strokes).tolist()
    overlap = actual[:, INDEX['overlap']].gt(0)
    choices = groups['choice'][0, :-1]
    if sections is not None:
        result.update(author_context=True,
                      changed_after_timing=int(choices.ne(groups['initial_choice'][0, :-1]).sum()))
    result.update(recognized=matched, observable=eligible,
                  recognition='masked_relationships_v2' if sections is not None else 'masked_relationships_v1',
                  overlapping=int(overlap.sum()), changes=int(choices[1:].ne(choices[:-1]).sum()),
                  candidate_selections=choices.bincount(minlength=3).tolist(),
                  mean_confidence=float(confidence.mean()))
    return result
