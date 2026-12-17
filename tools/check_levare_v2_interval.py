"""Relative-time reader, chronology, previously unseen fractions, and masking."""
from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np
import torch

from maichart.composer_v2.stream_codec import StreamCodec
from maichart.event_timing import EventPoint
from maichart.levare.group_data import HISTORY, PARALLEL_INDEX as I, PARALLEL_WIDTH
from maichart.levare.intervals import COUNT, GAPS, IntervalForecast, add_evidence, attach, stream
from maichart.levare.phrasing import RHYTHM, SOUND
from maichart.levare import reprise, responses


def decisions():
    codec = StreamCodec.fit(['1', '2', '3'], phases=[F(1, 56)])
    beats = [F(0), F(1, 4), F(7, 8), F(9), F(39, 4), F(10), F(561, 56), F(21, 2), F(100)]
    chart = [EventPoint(t, '1') for t in beats]
    target = codec.encode_points(chart)
    ids = torch.tensor([codec.tgt_id, *target])
    item = dict(input_ids=ids)
    attach(item, codec, chart, 0, F(0))
    routes = item['levare_interval_routes']
    ends = [0] + [i+1 for i, point in enumerate(target) if point == codec.event_end_id]
    states = [SimpleNamespace(beat=beat) for beat in [None, *beats]]
    assert not routes[:ends[1]+1].any()
    carry = routes[ends[5]+1]
    assert carry[GAPS.index(F(1, 4))] == 2 and carry[GAPS.index(F(1, 8))] == 10
    # Every possible suffix, including the unscored prefix and a rewind.
    for i in [*range(len(ids)), 18, 1]:
        timeline = SimpleNamespace(ends=ends, codec=codec, snapshots=states)
        batch = stream(timeline, target, 1, i, 'cpu')
        if batch is None:
            assert not routes[i:].any()
        else:
            assert torch.equal(batch[0], routes[i:])
        size = sum(at <= i for at in ends)
        part = SimpleNamespace(ends=ends[:size], codec=codec, snapshots=states[:size])
        step = stream(part, target[:i], 1, i, 'cpu')
        if step is None:
            assert not routes[i].any()
        else:
            assert torch.equal(step[0, 0], routes[i])
    fragment = dict(input_ids=torch.tensor([codec.tgt_id, *target[ends[5]:]]))
    attach(fragment, codec, chart, 5, chart[4].beat)
    assert torch.equal(fragment['levare_interval_routes'], routes[ends[5]:])
    votes = torch.randn((len(ids), COUNT))
    base = torch.zeros((len(ids), codec.vocab_size))
    add_evidence(base, votes, routes, torch.tensor([*codec.digits, codec.phase_id]))
    assert not base[:, list(codec.phases)].count_nonzero()
    assert not base[~routes.bool().any(-1)].count_nonzero()
    assert codec.decode_points(target) == chart


def forecast(device):
    torch.manual_seed(711)
    steps, frames = 14, 340
    obj = IntervalForecast().to(device)
    facts = torch.zeros((2, HISTORY+steps, PARALLEL_WIDTH), device=device)
    facts[:, HISTORY:, I['valid']] = 1.
    facts[:, HISTORY:, I['beat_gap']] = np.log1p(.5)
    facts[:, HISTORY:, I['tap']] = 1.
    clocks = torch.zeros((2, steps+1, 2), device=device)
    clocks[..., 0] = .5 * torch.arange(steps+1, device=device)
    signal = torch.randn(2, frames, SOUND + RHYTHM, device=device)
    signal[:, :, -1] = 1.
    signal[1, -85:, -1] = 0.
    grid = torch.arange(frames, device=device).repeat(2, 1) / 25.
    grid[1, -85:] = float('inf')
    batch = dict(levare_group_clock=clocks, levare_group_facts=facts,
                 levare_group_weight=torch.ones((2, steps+1), device=device),
                 levare_pulse=signal, condition=torch.ones(2, 1, device=device))
    plan = dict(obj.plan(batch), pulse_grid=grid)
    votes, prior, heard = obj(plan, facts, clocks)
    assert votes.shape == (2, steps+1, COUNT) and not votes.count_nonzero()
    loss = obj.objective(prior, heard, batch)['levare_interval_loss']
    (loss + votes[..., 0].sum()).backward()
    support = torch.ones((2, steps), dtype=torch.bool, device=device)
    support[:, 4:6] = False
    weighted = dict(batch, levare_interval_support=support,
                    sample_weight=torch.tensor([1., 1.6], device=device))
    identical = torch.zeros_like(prior, requires_grad=True)
    measure = obj.objective(identical, identical, weighted)['levare_interval_loss']
    grad, = torch.autograd.grad(measure, identical)
    assert grad[0].abs().sum() > 0 and not grad[:, 4:6].count_nonzero()
    torch.testing.assert_close(grad[1], 1.6 * grad[0])
    weighted['mechanics_rows'] = torch.tensor([False, True], device=device)
    measure = obj.objective(identical, identical, weighted)['levare_interval_loss']
    assert not torch.autograd.grad(measure, identical)[0][1].count_nonzero()
    obj.eval()
    assert obj.objective(identical, identical, weighted)['levare_interval_stats'][0] == steps - 3
    obj.train()
    for name, param in obj.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert obj.gain.grad.abs().item() > 0.
    obj.eval()
    with torch.no_grad():
        obj.gain.fill_(.06)
        votes, prior, heard = obj(plan, facts, clocks)
        assert not votes[:, 0].count_nonzero() and votes[:, 1:].abs().max() > 0.
        assert votes.abs().max() < .75
        assert not obj(dict(plan, interval_wave=plan['interval_wave'].roll(22, 1)), facts, clocks)[1].ne(prior).any()
        # Crop or extend the same chart. Never use a future row as history.
        changed = facts.clone()
        changed[:, HISTORY+5:] = torch.randn_like(changed[:, HISTORY+5:])
        alt = obj(plan, changed, clocks)[0]
        torch.testing.assert_close(votes[:, :6], alt[:, :6])
        for j in range(steps+1):
            single = obj(plan, facts[:, j:j+HISTORY], clocks[:, j:j+1])[0]
            torch.testing.assert_close(votes[:, j:j+1], single, atol=2.e-6, rtol=1.e-5)
        truncated = dict(levare_pulse=signal[1:2, :-85], condition=batch['condition'][1:])
        trimmed = obj.plan(truncated)['interval_wave']
        torch.testing.assert_close(trimmed, plan['interval_wave'][1:, :-85])
        assert not plan['interval_wave'][1, -85:].count_nonzero()
        stats = obj.objective(prior, heard, batch)['levare_interval_stats']
        assert stats[0] == 2 * (steps-1)
        batch['levare_group_weight'].zero_()
        assert not obj.objective(prior, heard, batch)['levare_interval_stats'].count_nonzero()


def check_responses():
    from check_levare_v2_music import sample
    from maichart.levare.group_data import observations
    from compare_levare_articulation import gesture_lengths, coverage, union
    song, _ = sample()
    data = SimpleNamespace(interval=True, group_schema='test', cache_dir=None)
    points = [EventPoint(F(str(t)), text) for t, text in (
        (0, '1h[8:1]'), (.5, '2-6[8:1]'), (1, '3'), (1.5, '4'), (2, '4/5'), (2.75, '2'),
        (3, '2h[4:1]'), (3.5, '3p6[4:2]'), (4.25, 'E5'), (4.5, 'Ch[2:1]'), (5, '6-2[4:1]'),
        (5.25, '1'), (5.75, '3'), (6, '4h[4:1]'), (6.5, '7-3[8:1]'), (7.25, '4/8'),
        (8, '2h[8:1]'), (8.75, '3-7[4:1]'), (9, '1'), (9.25, '2'), (9.75, '3'), (10, '6'),
        (10.5, '3'), (11.25, '5h[16:1]'), (12, '8-4[8:1]'), (12.5, '1h[4:2]'), (13, '1-5[8:1]'))]
    codec = StreamCodec.fit([p.note_text for p in points], phases=[F(1, 56)])
    rows = observations(points, song.clock, parallel_sweeps=True)
    table = reprise.table(data, song, points, rows, 0, len(points))
    evidence = table[:, -responses.WIDTH:]
    assert evidence.shape == (len(points), responses.WIDTH)
    assert not evidence[0].any()
    for i in (1, 3, 8, 14, 20):
        changed = points[:i] + [EventPoint(p.beat + int(j>0), '2h[16:1]') for j,p in enumerate(points[i:])]
        altered = observations(changed, song.clock, parallel_sweeps=True)
        seen = reprise.table(data, song, changed, altered, 0, len(points))
        np.testing.assert_allclose(seen[:i+1], table[:i+1], atol=.001)

    for cut in (0, 4, 18):
        source = reprise.prefix(data, song, points[:cut], rows[:cut])
        memory = reprise.RepriseMemory(song.clock, source, codec=codec)
        tokens = codec.encode_points(points[cut:])
        item = dict(input_ids=torch.tensor([codec.tgt_id, *tokens]))
        responses.attach(item, codec, points, cut, evidence[max(0,cut-1):])
        direct = item['levare_response']
        if cut == 0:
            for kind in range(4):
                assert direct[direct[:, 0] == kind, 1+responses.LIMIT:].count_nonzero(), kind
        trace = SimpleNamespace(codec=codec, ends=[0], landings=[None], reprise=memory)
        for j, token in enumerate(tokens, 1):
            k = cut+len(trace.ends)-1
            if token in codec.phases:
                memory.at(points[k].beat)
                trace.landings[-1] = True
            if token == codec.event_end_id:
                memory.append(points[k].beat, rows[k], points[k])
                trace.ends.append(j)
                trace.landings.append(None)
            step = responses.stream(trace, tokens[:j], 1, j, 'cpu')
            if step is None:
                assert not direct[j, 1+responses.LIMIT:].count_nonzero()
            else:
                torch.testing.assert_close(step[0, 0], direct[j], atol=.001, rtol=0.)
        full = responses.stream(trace, tokens, 1, 0, 'cpu')
        torch.testing.assert_close(full[0], direct, atol=.001, rtol=0.)
        # Rewind one event. A retry may retain its time or reject it too.
        # Neither case can read the discarded body's own length as an answer.
        final = memory.responses[-1]
        memory.pop()
        assert memory.pending == final
        memory.append(points[-1].beat, rows[-1], points[-1])
        assert memory.responses[-1] == final
        memory.pop()
        changed = points[-1].beat + F(1, 4)
        memory.at(changed)
        clone = reprise.RepriseMemory(song.clock, reprise.prefix(data, song, points[:-1], rows[:-1]),
                                      codec=codec)
        clone.at(changed)
        assert memory.pending == clone.pending
        memory.at(points[-1].beat)
        memory.append(points[-1].beat, rows[-1], points[-1])
        assert memory.responses[-1] == final
        for p in points[cut:]:
            memory.pop()
        assert len(memory.responses) == 1
        assert len(memory.points) == cut
    # The reference can suggest an unusual fraction from this very chart.
    points = [EventPoint(F(0), '1'), EventPoint(F(1,56), '2')]
    witness = np.zeros((3, 2, responses.LIMIT), dtype='f')
    witness[0, :, 0] = [2/responses.AGE_SCALE, .8]
    seq, weight = responses.proposals(codec, points, 2, F(10), witness)[0][0]
    assert seq == codec._time(F(10) + F(1,56)) and abs(weight-.8)<1.e-6
    assert responses.durations('1-5[8:1]*-6[4:1]') == (None, None)
    assert responses.durations('1-5[8:1]-1[4:1]') == (None, None)
    assert responses.durations('1h[8:1]/2h[4:1]') == (None, None)
    assert responses.durations('1-5[1##0.6]') == (None, None)
    one, many = [(0., 1.)], [(i/10, (i+1)/10) for i in range(10)]
    assert coverage(union(one), 0, 1) == coverage(union(many), 0, 1)
    assert gesture_lengths(one, 0, 1)['median_ms'] == 1000.
    assert gesture_lengths(many, 0, 1)['median_ms'] == 100.


if __name__ == '__main__':
    decisions()
    check_responses()
    forecast('cpu')
    if torch.cuda.is_available():
        forecast('cuda')
    print('PASS: relative onset forecast, digit routing, rare phases and causal stream replay')
