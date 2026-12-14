"""Reconsider a surprising opening after a sustained pace disagreement.

A single fast gesture, a repetitive layout and the estimated density on
their own never select a replacement. One independent model branch must
win at the original time and survive the ordinary playback checks.
"""
import math
import re
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch


POLICY = 'levare_pace_review_v1'
# Conservative excess over *twice* the higher musical estimate. These
# are not an event budget or a maximum length for a sweep.
EVIDENCE = 40.
MAX_REVIEWS = 2
_SIMPLE = re.compile(r'(?:[1-8][bx$]*|(?:[ABDE][1-8]|C)[bf]*)')


class KeepDraft(Exception):
    """There was no sufficiently grounded alternative."""


@dataclass(frozen=True)
class Proposal:
    start: int
    points: list
    hands: list
    guard: object


class PaceReview:
    def __init__(self, clock, curve, seconds, pressure):
        self.clock = clock
        self.trials = []
        self.observed = 0.
        # The linear interpolation of the upper envelope at all knots
        # is conservative, even where the two estimates cross.
        grid = np.asarray([(r['time_sec'], max(r['event_rate'], r['object_rate']))
                           for r in curve['points']], dtype=np.float64)
        seconds = np.asarray(seconds, dtype=np.float64)
        pressure = np.asarray(pressure, dtype=np.float64)
        if (not len(grid) or not len(seconds) or seconds.shape != pressure.shape
                or not np.isfinite(grid).all() or not np.isfinite(seconds).all()
                or not np.isfinite(pressure).all() or (np.diff(seconds) < 0).any()
                or (np.diff(grid[:, 0]) <= 0).any() or (pressure < 0).any() or (grid[:, 1] < 0).any()):
            raise ValueError('持续过密复核缺少有效的局部压力或强度曲线')
        self.times = np.union1d(grid[:, 0], seconds)
        rates = np.maximum(np.interp(self.times, grid[:, 0], grid[:, 1]),
                           np.interp(self.times, seconds, pressure))
        self.rate = np.maximum(rates, .75)
        increments = np.diff(self.times) * (self.rate[:-1] + self.rate[1:]) * .5
        self.mass = np.r_[0., np.cumsum(increments)]
        self.reset()

    @classmethod
    def from_plan(cls, clock, curve, plan):
        keep = plan['prep_valid'][0]
        seconds = plan['prep_seconds'][0, keep].detach().float().cpu().numpy()
        pressure = plan['prep_log_level'][0, keep].detach().float().clamp_max(10).expm1()
        return cls(clock, curve, seconds, pressure.cpu().numpy())

    def at(self, second):
        i = int(np.searchsorted(self.times, second, side='right')) - 1
        if i < 0:
            return (second - self.times[0]) * self.rate[0]
        rate = np.interp(second, self.times, self.rate)
        return self.mass[i] + (second - self.times[i]) * (self.rate[i] + rate) * .5

    def reset(self):
        self.tail = self.step = None
        self.total = self.cost = 0.
        self.seen = self.start = 0
        self.inspected = False

    def observe(self, points):
        # Only an uninterrupted run of equally spaced, individual contacts
        # qualifies. Leave chords, stars, held actions and rhythm changes alone.
        if not points or len(self.trials) >= MAX_REVIEWS:
            return None
        point = points[-1]
        if not _SIMPLE.fullmatch(point.note_text):
            self.reset()
            return None
        mass = self.at(self.clock.at(point.beat))
        if self.tail is None or len(points) != self.seen + 1 or points[-2] is not self.tail:
            # Rewinding or changing a candidate must discard its history.
            self.reset()
            self.start = len(points) - 1
        else:
            gap = point.beat - self.tail.beat
            if gap != self.step:
                self.start = len(points) - 2
                self.total = 0.
                self.inspected = False
                self.step = gap
            self.total += 1. - 2. * max(0., mass - self.cost)
            if self.total <= 0.:
                self.total = 0.
                self.start = len(points)-1
        self.tail, self.seen, self.cost = point, len(points), mass
        self.observed = max(self.observed, self.total)
        if self.inspected or self.total < EVIDENCE:
            return None
        # A genuinely fast phrase can have many more hits than predicted.
        # The *ratio* must also be extreme, not just the absolute surplus.
        upper = mass - self.at(self.clock.at(points[self.start].beat))
        if len(points) - self.start - 1 < 4. * upper:
            return None
        self.inspected = True
        return self.start

    def report(self):
        return dict(policy=POLICY, max_excess=round(self.observed, 3), attempts=len(self.trials),
                    accepted=sum(t['accepted'] for t in self.trials), trials=self.trials)

    def reconsider(self, points, start, *, end, make_sampler, new_guard, seed, device, hand_memory):
        from maichart.composer_v2.stream_generate import GrammarDeadEnd, GridDurationRejected, RefreshContext

        opening, last = points[start], points[-1]
        then, now = self.clock.at(opening.beat), self.clock.at(last.beat)
        estimate = self.at(now) - self.at(then)
        audit = dict(accepted=False, first_beat=str(opening.beat), last_beat=str(last.beat),
                     start_sec=then, end_sec=now, original_groups=len(points)-start,
                     expected_upper=round(float(estimate), 3), original_note=opening.note_text,
                     excess=round(float(self.total), 3))
        self.trials.append(audit)
        rng = torch.Generator(device=device).manual_seed(seed ^ (0x27B157D3614AB981 + len(self.trials)))
        try:
            trial = self._propose(points, start, end, rng, make_sampler, new_guard, hand_memory, audit)
        except (GrammarDeadEnd, GridDurationRejected, RefreshContext, KeepDraft) as exc:
            audit['reason'] = str(exc) if isinstance(exc, KeepDraft) else 'no_legal_proposal'
            return None
        # Compare at the SAME elapsed time. The candidate may naturally
        # propose a later onset, but cannot buy a better score with a void.
        n = sum(p.beat <= last.beat for p in trial.points)
        audit.update(proposed_groups=n, proposed_note=trial.points[0].note_text)
        if abs(n - 1 - estimate) >= abs(len(points) - start - 1 - estimate) / 2:
            audit.update(reason='still_disagrees')
            return None
        audit.update(accepted=True, reason='preferred_opening', next_beat=str(trial.points[-1].beat))
        self.reset()
        return trial

    def _propose(self, points, start, end, rng, make_sampler, new_guard, hand_memory, audit):
        from maichart.composer_v2.hand_timeline import describe
        from maichart.composer_v2.generate import _check_window
        from maichart.composer_v2.codec import atom_components

        original = points[start]
        previous = points[:start]
        guard = new_guard()
        for p in previous:
            guard.commit(p)

        def prefer(codec, logits, allowed):
            old = codec.ids[atom_components(original.note_text)[0]]
            choices = sorted(set(allowed))
            if old not in choices:
                raise KeepDraft('old_kind_unavailable')
            values = logits[choices].detach().float().cpu()
            best = int(values.argmax())
            odds = float(values[best] - values[choices.index(old)])
            audit.update(original_kind=codec.tokens[old], preferred_kind=codec.tokens[choices[best]],
                         log_advantage=round(odds, 4))
            if odds < math.log(2.):
                raise KeepDraft('no_stronger_opening')

        current = []
        readouts = []
        editor = None
        after = previous[-1].beat if previous else -1
        covered = self.clock.at(original.beat)
        # Spend at most as many proposals as the passage already took.
        # Never shorten a duration, move a note or admit a bypass here.
        for _ in range(len(points) - start):
            if editor is None:
                editor = make_sampler(previous + current, trial_rng=rng)
                editor.gap_recovery = None
                editor.retry_allow_eos = False
                ids = []
                count = 0
            fixed = None
            if not current:
                editor.pace_opening = prefer
                fixed = SimpleNamespace(beat=original.beat, beat_only=True)
            editor._active_guard = guard
            encoded = editor.propose(ids, after, end, fixed=fixed)
            if not encoded or encoded[0] == editor.codec.eos_id:
                raise KeepDraft('no_continuation')
            point, = editor.codec.decode_points(encoded)
            if not current and (point.beat != original.beat or 'preferred_kind' not in audit
                                or editor.codec.tokens[encoded[len(editor.codec._time(original.beat))]] != audit['preferred_kind']):
                raise KeepDraft('unverified_opening')
            # Do not consume a musically active passage with a gap. Existing
            # long gestures are allowed to cover the time before the next hit.
            when = self.clock.at(point.beat)
            if when > covered and self.at(when) - self.at(covered) > 4.:
                raise KeepDraft('unsupported_pause')
            guard, _ = _check_window(guard, [point])
            if guard is None:
                raise KeepDraft('conflict')
            covered = max(covered, when)
            for _, _, duration in describe(point.note_text, self.clock.bpm(point.beat))[1]:
                covered = max(covered, when + duration)
            current.append(point)
            ids.extend(encoded)
            readouts.append((encoded, editor.committed_hands(ids) if hand_memory else None))
            if point.beat >= points[-1].beat:
                return Proposal(start, current, readouts, guard)
            after = point.beat
            count += 1
            if count >= editor.model.config.refresh_events or (
                    editor.dataset._evidence_v2() and after >= editor.reference_refresh_beat):
                editor = None
        raise KeepDraft('no_improvement')
