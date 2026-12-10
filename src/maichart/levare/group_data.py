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
from .cache import read_or_build
from .data import LevareDataset, _quality_curve

SCHEMA = 'levare_group_facts_v3'
PARALLEL_SCHEMA = 'levare_group_facts_v4'
# Local receptive field, independent of musical boundaries. Active routes and
# running history are carried separately for as long as they are relevant.
HISTORY = 8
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
def _pair_steps(before, after):
    """Match the unordered pads only when the locally shortest link is unique."""
    direct = tuple(_step(a, b) for a, b in zip(before, after))
    crossed = tuple(_step(a, b) for a, b in zip(before, reversed(after)))
    direct_distance, crossed_distance = sum(map(abs, direct)), sum(map(abs, crossed))
    if direct_distance == crossed_distance:
        return (), after
    steps, ordered = (direct, after) if direct_distance < crossed_distance else (crossed, after[::-1])
    if max(map(abs, steps)) > 2 or not any(steps):
        return (), after
    return steps, ordered


def _paired_motion(row, previous, pads, gap):
    # Mixed chords, rests and long jumps carry no positive evidence about
    # two lines of taps. No assumed L/R assignment survives an uncertain link.
    if (len(pads) != 2 or not row[INDEX['tap']]
            or max(row[INDEX[k]] for k in ('slide', 'hold', 'touch', 'touch_hold'))):
        return (), ()
    pair = tuple(int(p[1]) for p in pads)
    if not previous.tap_pair or not 0 < gap <= .35:
        return pair, ()
    steps, pair = _pair_steps(previous.tap_pair, pair)
    if not steps:
        return pair, ()
    low, high = sorted(steps)
    row[PARALLEL_INDEX['pair_step_low']] = low / 2
    row[PARALLEL_INDEX['pair_step_high']] = high / 2
    prior = previous.pair_steps
    if not prior or not .5 <= gap / previous.gap <= 2.:
        return pair, steps
    a, b = (p * s for p, s in zip(prior, steps))
    if a > 0 and b > 0:
        row[PARALLEL_INDEX['paired_sweep' if low * high > 0 else 'counter_sweep']] = 1
    elif a < 0 and b < 0:
        row[PARALLEL_INDEX['paired_turn']] = 1
    elif any(p == s == 0 and prior[1-i] * steps[1-i] > 0
             for i, (p, s) in enumerate(zip(prior, steps))):
        row[PARALLEL_INDEX['anchored_sweep']] = 1
    return pair, steps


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
    step = _step(previous.key, key)
    before = previous.previous_step
    repeat = bool(key and previous.before == key and previous.key and previous.key != key)
    direction = step * before if abs(step) < 4 and abs(before) < 4 else 0
    row[INDEX['clockwise']] = 0 < step < 4
    row[INDEX['counterclockwise']] = -4 < step < 0
    row[INDEX['distance']] = abs(step) / 4
    row[INDEX['skip_distance']] = abs(_step(previous.before, key)) / 4
    row[INDEX['same_key']] = bool(key and previous.key == key)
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
        if route.end <= elapsed + 1.e-7:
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
    return History(point.beat, second, key, previous.key, step, gap, run, tuple(active),
                   count, totals, density, pair, pair_steps), row.clip(-8, 8).astype(np.float16)


def observations(points, clock, *, parallel_sweeps=False):
    state = History()
    rows = np.zeros((len(points), PARALLEL_WIDTH if parallel_sweeps else WIDTH), dtype=np.float16)
    for i, point in enumerate(points):
        state, rows[i] = observe(state, point, clock, parallel_sweeps=parallel_sweeps)
    return rows


def _pack(rows, *, parallel_sweeps=False):
    # Lossless for binary fields. Store the other columns as half precision.
    binary, scalar = _columns(parallel_sweeps)
    return dict(binary=np.packbits(rows[:, binary].astype(np.uint8), axis=1),
                scalar=rows[:, scalar].copy())


BINARY = tuple([*range(len(EVENT_FIELDS)), INDEX['clockwise'], INDEX['counterclockwise'],
                INDEX['same_direction'], INDEX['axis_return'], INDEX['release'],
                INDEX['passes_pad'], INDEX['at_tail'], INDEX['pretrace_step'], INDEX['pretrace_end'],
                *range(INDEX['pad_1'], INDEX['pad_8'] + 1), INDEX['valid']])
SCALAR = tuple(i for i in range(WIDTH) if i not in BINARY)


PARALLEL_BINARY = (*BINARY[:-1], *(PARALLEL_INDEX[k] for k in PARALLEL_RELATIONS), PARALLEL_INDEX['valid'])
PARALLEL_SCALAR = tuple(i for i in range(PARALLEL_WIDTH) if i not in PARALLEL_BINARY)


def _columns(parallel_sweeps):
    return (PARALLEL_BINARY, PARALLEL_SCALAR) if parallel_sweeps else (BINARY, SCALAR)


def _unpack(values, *, parallel_sweeps=False):
    binary, scalar = _columns(parallel_sweeps)
    rows = np.empty((len(values['scalar']), len(binary) + len(scalar)), dtype=np.float16)
    rows[:, binary] = np.unpackbits(values['binary'], axis=1, count=len(binary))
    rows[:, scalar] = values['scalar']
    return rows


def group_item(rows, begin, end, clock, cursor, points, item, codec):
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
    weights = np.zeros(length + 1, np.float32)
    if length:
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
    item.update(levare_group_facts=torch.from_numpy(facts), levare_group_clock=torch.from_numpy(times),
                levare_group_index=torch.from_numpy(query), levare_group_weight=torch.from_numpy(weights))


class LevareV2Dataset(LevareDataset):
    parallel_sweeps = False

    def __init__(self, *args, parallel_sweeps=False, **kwargs):
        self.parallel_sweeps = parallel_sweeps
        super().__init__(*args, **kwargs)
        # Deterministically sample both short and dense charts before workers
        # start. This also warms the very same file and memory caches.
        unique = {(song.chart_sha256 or str(song.source_path), song.difficulty): song
                  for song in self.songs}
        ordered = sorted(unique.values(), key=lambda song: len(song.points))
        selected = np.linspace(0, len(ordered)-1, min(len(ordered), 32), dtype=int)
        self._group_builds = 0
        started = time.perf_counter()
        for i in selected:
            self._facts(ordered[i])
        seconds = time.perf_counter() - started
        binary, scalar = _columns(self.parallel_sweeps)
        row_bytes = (len(binary)+7)//8 + 2 * len(scalar)
        self.audit['configuration_groups'] = dict(
            schema=self.group_schema, charts=len(ordered), sampled=len(selected), built=self._group_builds,
            seconds=round(seconds, 4), cache_hits=len(selected) - self._group_builds,
            estimated_seconds=round(seconds * len(ordered) / max(1, len(selected)), 2),
            estimated_bytes=sum(512 + len(song.points)*row_bytes for song in ordered),
            history_events=HISTORY, full_judge_on_training_path=False)

    def reader_examples(self):
        """Bounded sample of training events, respecting region approval."""
        pieces = []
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
            eligible = np.flatnonzero(approved & (rows[:, -1] > 0))
            if len(eligible):
                indices = np.linspace(0, len(eligible)-1, min(len(eligible), 512), dtype=int)
                # Subsample endpoints, never join distant events or cross an
                # excluded region when learning a continuation from its prefix.
                at = eligible[indices, None] + np.arange(-HISTORY, 1)
                visible = (at >= 0) & approved[at.clip(min=0)]
                visible = np.logical_and.accumulate(visible[:, ::-1], axis=1)[:, ::-1]
                pieces.append(rows[at.clip(min=0)] * visible[..., None])
        return torch.from_numpy(np.concatenate(pieces)).float() if pieces else None

    @property
    def group_schema(self):
        return PARALLEL_SCHEMA if self.parallel_sweeps else SCHEMA

    def _prefix(self, clock, points):
        # Mutable builder belongs to this dataset, not the shared audio cache.
        # Existing samplers only keep immutable snapshots of their own prefix.
        if getattr(self, '_prefix_clock', None) is not clock:
            self._prefix_clock = clock
            self._prefix_keys = []
            self._prefix_states = [History()]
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
        if not song.chart_sha256:
            return observations(song.points, song.clock, parallel_sweeps=self.parallel_sweeps)
        if not hasattr(self, '_group_tables'):
            self._group_tables = OrderedDict()
        key = (song.chart_sha256, song.difficulty, REFERENCE_COMMIT,
               tuple(song.clock.beats), tuple(song.clock.bpms), float(song.clock.seconds[0]))
        if key not in self._group_tables:
            n = len(song.points)
            binary_columns, scalar_columns = _columns(self.parallel_sweeps)

            def valid(arrays):
                binary, scalar = arrays.get('binary'), arrays.get('scalar')
                return (binary is not None and scalar is not None and binary.dtype == np.uint8
                        and binary.shape == (n, (len(binary_columns)+7)//8)
                        and scalar.shape == (n, len(scalar_columns)) and scalar.dtype == np.float16
                        and np.isfinite(scalar).all())

            def build():
                self._group_builds += 1
                rows = observations(song.points, song.clock, parallel_sweeps=self.parallel_sweeps)
                return _pack(rows, parallel_sweeps=self.parallel_sweeps)

            data = read_or_build(self.cache_dir, self.group_schema, key, build, valid, single_writer=True)
            self._group_tables[key] = _unpack(data, parallel_sweeps=self.parallel_sweeps)
            if len(self._group_tables) > 64:
                self._group_tables.popitem(last=False)
        self._group_tables.move_to_end(key)
        return self._group_tables[key]

    def build_stream(self, song, points, cursor, *, target=(), **kwargs):
        item = super().build_stream(song, points, cursor, target=target, **kwargs)
        begin = kwargs.get('_prefix_end')
        if begin is not None and points is song.points:
            rows = self._facts(song)
            full = points
        else:
            omitted = kwargs.get('history_exclude', ())
            committed = [p for p in points if p.beat not in omitted]
            begin = len(committed)
            full = [*committed, *target]
            if target:
                rows = observations(full, song.clock, parallel_sweeps=self.parallel_sweeps)
            else:
                state, rows = self._prefix(song.clock, committed)
                item['_group_snapshot'] = state
                if not rows:
                    rows = np.empty((0, PARALLEL_WIDTH if self.parallel_sweeps else WIDTH), dtype=np.float16)
        group_item(rows, begin, begin + len(target), song.clock, cursor, full, item, self.codec)
        # Never condition the v2 automatic proposal on a future chart curve.
        item['curve_teacher_allowed'] = False
        return item


class StreamingGroups:
    """One small decision per completed event. Timelines can rewind independently."""

    def __init__(self, snapshot, codec, clock, module, batch, plan):
        self.codec, self.clock = codec, clock
        self.module, self.batch, self.plan = module, batch, plan
        self.snapshots = [snapshot]
        self.rows = [batch['levare_group_facts']]
        self.writes = [module(batch, plan)['delta']]
        self.ends = [0]
        self.tokens = ()

    def read(self, target, prefix_length, start):
        # A sampler may rewind its KV cache and read an earlier branch without
        # discarding the shared audio. Compare actual IDs, never just lengths.
        end = self.ends[-1]
        if end > len(target) or self.tokens != tuple(target[:end]):
            while self.ends[-1] and tuple(target[:self.ends[-1]]) != self.tokens[:self.ends[-1]]:
                self.snapshots.pop()
                self.rows.pop()
                self.writes.pop()
                self.ends.pop()
            self.tokens = self.tokens[:self.ends[-1]]
        for i in range(self.ends[-1], len(target)):
            if target[i] != self.codec.event_end_id:
                continue
            event, = self.codec.decode_points(target[self.ends[-1]:i+1])
            state, row = observe(self.snapshots[-1], event, self.clock, parallel_sweeps=self.module.parallel_sweeps)
            self.ends.append(i + 1)
            self.tokens = tuple(target[:i+1])
            self.snapshots.append(state)
            recent = self.rows[-1]
            values = torch.from_numpy(row).to(device=recent.device, dtype=recent.dtype, non_blocking=True)
            facts = torch.cat((recent[:, 1:], values.view(1, 1, -1)), dim=1)
            self.rows.append(facts)
            stamp = [float(event.beat), math.log1p(self.clock.bpm(event.beat) / 120)]
            query = dict(self.batch, levare_group_facts=facts, levare_group_clock=facts.new_tensor([[stamp]]))
            self.writes.append(self.module(query, self.plan)['delta'])
        at = prefix_length - 1
        if start >= at + self.ends[-1]:
            return self.writes[-1].expand(-1, prefix_length + len(target) - start, -1)
        pieces = []
        if start < at:
            pieces.append(self.writes[0].new_zeros((1, at-start, self.writes[0].size(2))))
        for low, high, delta in zip(self.ends, self.ends[1:] + [len(target)+1], self.writes):
            count = at + high - max(at + low, start)
            if count > 0:
                pieces.append(delta.expand(-1, count, -1))
        return torch.cat(pieces, 1)


@torch.no_grad()
def report_groups(points, clock, model, plan, options):
    """Score only the retained chart, excluding failed drafts and retries."""
    enabled = (options.get('intent_mode', 'auto') == 'auto' and options.get('intent_strength', 1.) > 0
               and plan is not None and options.get('group_ready', True))
    result = dict(enabled=enabled, events=len(points), recognized=0, overlapping=0,
                  changes=0, mean_confidence=0.)
    if not enabled or not points:
        return result
    observed = observations(points, clock, parallel_sweeps=model.levare_group.parallel_sweeps)
    facts = np.zeros((HISTORY + len(points), observed.shape[1]), dtype=np.float32)
    facts[HISTORY:] = observed
    stamps = [[float(b), math.log1p(clock.bpm(b) / 120)] for b in [0, *(p.beat for p in points)]]
    device = plan['vectors'].device
    query = dict(options, levare_group_facts=torch.from_numpy(facts)[None].to(device),
                 levare_group_clock=torch.tensor([stamps], device=device))
    groups = model.levare_group(query, plan)
    confidence = groups['confidence'][0, :-1]
    # Soft slot activations can all be near 0.5 during a short fine-tune.
    # Compare the predicted movement with the observable event instead of
    # counting every slightly positive slot as another independent gesture.
    actual = query['levare_group_facts'][0, HISTORY:]
    matched, eligible = model.levare_group.masked_recognition(actual).tolist()
    overlap = actual[:, INDEX['overlap']].gt(0)
    choices = groups['choice'][0, :-1]
    result.update(recognized=matched, observable=eligible, recognition='masked_relationships_v1',
                  overlapping=int(overlap.sum()), changes=int(choices[1:].ne(choices[:-1]).sum()),
                  candidate_selections=choices.bincount(minlength=3).tolist(),
                  mean_confidence=float(confidence.mean()))
    return result
