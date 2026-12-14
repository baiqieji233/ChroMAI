"""Regressions for an optional typeless pressure check and atomic alternative."""
from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np
import torch

from maichart.composer_v2.generate import validate_intent_options
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.composer_v2.stream_generate import RefreshContext
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare.pace_review import PaceReview
from maichart.tempo_clock import TempoClock


def reader(rate=1., objects=None, pressure=1.):
    clock = TempoClock([EventTempo(F(0), 180.)], 0.)
    curve = dict(points=[dict(time_sec=t, event_rate=rate, object_rate=objects or rate)
                         for t in (.5, 3., 7.)])
    return PaceReview(clock, curve, [0., 4., 10.], [pressure]*3)


def run(count, step=F(1,8)):
    return [EventPoint(i*step, str(1+i%8)) for i in range(count)]


def scan(calc, points):
    for i in range(1, len(points)+1):
        pivot = calc.observe(points[:i])
        if pivot is not None:
            return pivot, i
    return None


def check_clock():
    reference = run(224)
    assert scan(reader(), run(4)) is None
    # No absolute cap on loop length, no dependence on which hand was used.
    for high in (reader(rate=12), reader(objects=12), reader(pressure=12)):
        assert scan(high, reference) is None
    assert scan(reader(rate=7.), run(113)) is None
    assert scan(reader(), run(28)) is None
    assert scan(reader(), run(140, F(1,1))) is None
    for special in ('1/5', '2-6[8:1]', '3h[4:2]'):
        partial = run(64)
        partial[31] = EventPoint(partial[31].beat,special)
        assert scan(reader(),partial) is None
    # A discontinuity, a new cadence, or a rollback clears stale evidence.
    calc = reader()
    assert scan(calc, run(33)) is None
    assert scan(calc, run(33)) is None
    partial = run(33) + [EventPoint(F(33,8)+i*F(1,4),'1') for i in range(27)]
    assert scan(reader(),partial) is None
    pivot, index = scan(reader(), reference)
    assert pivot == 0 and 40 < index < 60
    steady = reader()
    assert abs(steady.at(10.) - steady.at(0.) - 10.) < 1.e-6
    try:
        reader(pressure=np.nan)
    except ValueError:
        pass
    else:
        raise AssertionError('Nonfinite pressure accepted')


class Guard:
    def __init__(self, bad=False):
        self.notes = []
        self.bad = bad
        self.last_conflicts = []
        self.last_reason = 'blocked'

    def accepts(self, point):
        return not self.bad

    def commit(self, point):
        self.notes.append(point)


class Sampler:
    def __init__(self, form, codec):
        self.form, self.codec = form, codec
        self.model = SimpleNamespace(config=SimpleNamespace(refresh_events=16))
        self.dataset = SimpleNamespace(_evidence_v2=lambda: False)

    def propose(self, ids, after, end, *, fixed):
        if self.form == 'truncated':
            raise RefreshContext('out of space')
        if fixed is not None:
            value = torch.zeros(self.codec.vocab_size)
            value[self.codec.ids['N:tap']] = 1.
            value[self.codec.ids['N:slide']] = 1.1 if self.form == 'uncertain' else 4.
            self.pace_opening(self.codec, value, self.codec.kind_ids)
            return self.codec.encode_points([EventPoint(fixed.beat, '2-6[4:5]')])
        gap = {'same':F(1,8),'skips':F(25)}.get(self.form, F(6))
        return self.codec.encode_points([EventPoint(after+gap,'6')])


def check_alternatives():
    codec = StreamCodec.fit(['2-6[4:5]', '1', '5'], phases=[F(k,8) for k in range(8)])
    for mode, expected in [('ok','preferred_opening'), ('same','still_disagrees'),
                           ('skips','unsupported_pause'), ('uncertain','no_stronger_opening'),
                           ('blocked','conflict'), ('truncated','no_legal_proposal')]:
        test = reader()
        points = run(100)
        pivot, n = scan(test, points)
        initial = points[:n]
        probe = test.reconsider(initial,pivot,end=F(100),new_guard=lambda:Guard(mode=='blocked'),
            make_sampler=lambda *a, **kw: Sampler(mode,codec),seed=1234,device='cpu',hand_memory=False)
        assert initial == points[:n]
        assert test.trials[0]['reason'] == expected, test.trials
        if mode == 'ok':
            assert probe and probe.points[0].beat == points[pivot].beat
            assert probe.points[-1].beat >= initial[-1].beat
            assert test.report()['accepted'] == 1
        else:
            assert probe is None and test.report()['accepted'] == 0
            for j in range(n+1, len(points)+1):
                assert test.observe(points[:j]) is None


def check_capability():
    args = SimpleNamespace(levare_pace_review=True, intent_mode='auto', intent_strength=1.)
    inspection = dict(family='levare_v2', generation_capabilities=dict(levare_pace_review=True))
    validate_intent_options(args, inspection)
    for kwargs, meta in [(dict(intent_mode='off'),inspection),(dict(intent_strength=0.),inspection),
                         ({},dict(family='levare_v1',generation_capabilities={}))]:
        try:
            validate_intent_options(SimpleNamespace(**{**vars(args), **kwargs}), meta)
        except ValueError:
            continue
        raise AssertionError('A check without its conditioning signal was enabled')


if __name__ == '__main__':
    check_clock()
    check_alternatives()
    check_capability()
    print('PASS: pressure agreement, uninterrupted gestures, opt-in controls and full rollback.')
