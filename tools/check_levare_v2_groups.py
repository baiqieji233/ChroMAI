"""CPU checks for Levare v2 observation, causality, intervention and rollback."""
from fractions import Fraction
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np
import torch

from maichart.composer_v2.model import ComposerV2Config, build_model
from maichart.composer_v2.stream_data import collate_stream
from maichart.composer_v2.train import _select_loss_positions
from maichart.event_timing import EventPoint, EventTempo
from maichart.tempo_clock import TempoClock
from maichart.levare.group_data import (
    HISTORY, INDEX, SHAPE, LevareV2Dataset, StreamingGroups, observations, _pack, _unpack,
)
from check_levare_v2_contract import fixture


def contacts(text, division=16, bpm=120, *, parallel_sweeps=False):
    clock = TempoClock([EventTempo(Fraction(0), bpm)], 0.)
    notes = [EventPoint(Fraction(i * 4, division), t) for i, t in enumerate(text) if t]
    rows = observations(notes, clock, parallel_sweeps=parallel_sweeps)
    np.testing.assert_array_equal(rows, _unpack(_pack(rows, parallel_sweeps=parallel_sweeps),
                                               parallel_sweeps=parallel_sweeps))
    return rows


def check_relationships():
    sweep = contacts('123', 32)
    turn = contacts('121', 32)
    slower = contacts('123', 24)
    assert sweep[-1, INDEX['ring_continuation']] == 1
    assert turn[-1, INDEX['return_in_two']] == 1 and turn[-1, INDEX['turn_back']] == 1
    np.testing.assert_array_equal(sweep[:, :len(SHAPE)], slower[:, :len(SHAPE)])
    assert slower[-1, INDEX['seconds_gap']] > sweep[-1, INDEX['seconds_gap']]
    for bpm in (90, 120, 150, 180, 200, 240):
        arc = contacts(['1>4[8:1]', '2', '3', '4'], bpm=bpm)
        straight = contacts(['1-5[8:1]', '2', '3', '4'], bpm=bpm)
        assert arc[-1, INDEX['pretrace_end']] == 1 and not straight[-1, INDEX['pretrace_end']]
        assert abs(arc[0, INDEX['wait']] - 60/bpm) < .001
        for pad in ('5', '6'):
            tail = contacts(['1-5[8:1]', '', '', pad], 8, bpm)
            assert bool(tail[-1, INDEX['at_tail']]) == (pad == '5')
    for kind in ('p', 'q', 'pp', 'qq'):
        route = contacts([f'1{kind}5[8:1]'])
        assert route[0, INDEX['slide_' + kind]]
    stagger = contacts(['1>4[4:1]', '2', '3-7[4:1]', '4', '5'])
    assert stagger[2, INDEX['overlap']] and stagger[2, INDEX['waiting']]
    assert stagger[-1, INDEX['tracing']] and stagger[-1, INDEX['waiting']]
    left = contacts(['1>4[8:1]*>5[8:1]', '2', '3', '4'])
    right = contacts(['1>5[8:1]*>4[8:1]', '2', '3', '4'])
    assert left[-1, INDEX['pretrace_end']] == 1
    np.testing.assert_array_equal(left, right)
    assert contacts(['1-5[8:1]/4-8[2##0.5]'])[0, INDEX['overlap']] == 0
    assert contacts(['1-5[8:1]/4-8[8:1]'])[0, INDEX['overlap']] == 1


def check_model(root, parallel_sweeps=False):
    torch.set_num_threads(1)
    torch.manual_seed(51)
    data = LevareV2Dataset(fixture(root), cache_dir=root/'cache', audio_backend='native',
                           max_tokens=256, landmark_actions=True, training_window_events=8,
                           parallel_sweeps=parallel_sweeps)
    cfg = ComposerV2Config(d_model=32, nhead=4, layers=2, dim_feedforward=64,
                           audio_layers=1, song_layers=1, dropout=0., audio_backend='native',
                           sequence_policy='continuous_events_v1', family='levare_v2',
                           levare_action_grounding=True, levare_action_selection=True, max_tokens=256,
                           levare_parallel_sweeps=parallel_sweeps)
    model = build_model(cfg, data.codec)
    # Every cold-start task uses real neighbouring events from the same
    # approved prefix. Initializing the new heads must not consume main RNG.
    examples = data.reader_examples()
    assert examples.shape[1] == HISTORY + 1
    assert examples[0, :-1].count_nonzero() == 0
    torch.testing.assert_close(examples[1:, -2], examples[:-1, -1])
    rng = torch.get_rng_state()
    assert model.levare_group.initialize_reader(examples, 51) == len(examples)
    assert torch.equal(rng, torch.get_rng_state())
    assert model.levare_group.updates.item() == 0
    assert model.levare_group.write.weight.count_nonzero() == 0
    batch = collate_stream([data[0], data[1]])
    model.levare_group.progress = 1.
    loss, metrics = model.loss(model(batch), batch)
    assert torch.isfinite(loss) and metrics['levare_group_mass'] > 0
    loss.backward()
    for name in ('encoder.0', 'membership', 'teacher.0', 'rank', 'write', 'propose', 'recognize'):
        weight = model.levare_group.get_submodule(name).weight
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0, name
    model.eval()
    with torch.no_grad():
        group = model.levare_group
        # Vary speed independently of shape. The complete future is available
        # only to this demonstration reader, never to the automatic selector.
        rows = torch.from_numpy(np.stack([contacts(text, division, parallel_sweeps=parallel_sweeps)
                                          for text, division in [('123', 32), ('121', 32), ('123', 24)]])).float()
        demonstrated = group._demonstration(rows, torch.ones(3, 3))
        torch.testing.assert_close(demonstrated[0], demonstrated[2])
        assert torch.dist(demonstrated[0, 0], demonstrated[1, 0]) > 0
        plan = model.encode_audio(batch)['levare_plan']
        assert group(batch, plan)['delta'].abs().max() == 0
        # The direct action channel is neutral at migration. After activation,
        # the same relative movement must rotate with the last committed Tap.
        group.updates.fill_(64)
        action = torch.ones(1, 1, 32)
        first = torch.zeros_like(batch['levare_group_facts'][:1, :HISTORY])
        first[0, -1, INDEX['tap']] = 1
        first[0, -1, INDEX['pad_1']] = 1
        second = first.clone()
        second[0, -1, INDEX['pad_1']] = 0
        second[0, -1, INDEX['pad_2']] = 1
        original_steps = group._action_delta(action, first)[..., :8]
        shifted_steps = group._action_delta(action, second)[..., :8]
        torch.testing.assert_close(shifted_steps, original_steps.roll(1, -1))
        assert 0 < original_steps.abs().max() <= .65
        assert group._action_delta(torch.zeros_like(action), first).count_nonzero() == 0
        group.write.weight.normal_(0, .08)
        # Query-only diagnostics must apply the same movement bias as normal
        # scoring, even after a Tap is followed by a Slide.
        full = model(batch)
        compact = dict(batch)
        _select_loss_positions(compact)
        sparse = model(compact)
        positions = compact['loss_positions']
        torch.testing.assert_close(sparse['logits'], full['logits'].flatten(0, 1)[positions])
        torch.testing.assert_close(model.loss(full, batch)[0], model.loss(sparse, compact)[0])
        taps = batch['input_ids'].eq(data.codec.ids['N:tap'])
        slides = batch['input_ids'].eq(data.codec.ids['N:slide'])
        assert taps.any() and slides.any()
        queries = (taps | slides).nonzero(as_tuple=True)
        buttons = model.decode(batch, model.encode_audio(batch), incremental=False, button_queries=queries)
        torch.testing.assert_close(buttons, full['logits'][queries].index_select(-1, model.rim_button_ids))
        guarded = dict(batch, gesture_positions=torch.empty(0))
        _select_loss_positions(guarded)
        assert 'loss_positions' not in guarded
        baseline = group(batch, plan)['delta']
        altered = batch['levare_group_facts'].clone()
        altered[:, HISTORY+2:] = torch.randn_like(altered[:, HISTORY+2:])
        changed = group(dict(batch, levare_group_facts=altered), plan)['delta']
        torch.testing.assert_close(baseline[:, :3], changed[:, :3], rtol=0, atol=0)
        assert (baseline[:, 3:]-changed[:, 3:]).abs().max() > 0
        alternate = dict(batch, levare_group_override=torch.ones(1, 1, 32))
        assert (model(batch)['logits']-model(alternate)['logits']).abs().max() > 0
        disabled = model(dict(batch, group_ready=False))['logits']
        torch.testing.assert_close(disabled, model(dict(batch, levare_skip_groups=True))['logits'])
        song = data.songs[0]
        for _ in range(32):
            for keys in ('123','121'):
                draft = replace(song, chart_sha256=None, points=[
                    EventPoint(Fraction(i, 4), pad) for i, pad in enumerate(keys)])
                assert data._facts(draft)[-1, INDEX['return_in_two']] == (keys == '121')
        prefix = song.points[:8]
        item = data.build_stream(song, prefix, prefix[-1].beat)
        controls = collate_stream([item])
        controls.update(intent_seed=22)
        plan = model.encode_audio(controls)['levare_plan']
        def make_timeline():
            return StreamingGroups(item['_group_snapshot'], data.codec, song.clock, group, controls, plan)
        timeline = make_timeline()
        size = len(item['input_ids'])
        a = data.codec.encode_points(song.points[8:13])
        b = data.codec.encode_points([EventPoint(p.beat, '1') for p in song.points[8:12]])
        original = timeline.read(a, size, 0).clone()
        fork = timeline.read(b, size, 0)
        torch.testing.assert_close(fork, make_timeline().read(b, size, 0), rtol=0, atol=0)
        for _ in range(100):
            torch.testing.assert_close(timeline.read(a, size, 0), original, rtol=0, atol=0)
        assert len(timeline.ends) == 6
        rebuilt = data.build_stream(song, song.points[:13], song.points[12].beat)
        fresh = collate_stream([rebuilt])
        fresh.update(intent_seed=22)
        torch.testing.assert_close(original[:, -1:], group(fresh, plan)['delta'], rtol=1.e-5, atol=1.e-6)
        assert torch.count_nonzero(original[:, :size-1]) == 0
        check = data.build_stream(song, prefix, prefix[-1].beat, training=True, target=song.points[8:13])
        direct = collate_stream([check])
        direct.update(intent_seed=22)
        expected = group(direct, plan)['delta']
        for i, end in enumerate(timeline.ends):
            torch.testing.assert_close(original[:, size-1+end], expected[:, i], rtol=1.e-5, atol=1.e-6)
        if parallel_sweeps:
            from maichart.levare.group_data import PARALLEL_INDEX
            points = [EventPoint(prefix[-1].beat + Fraction(i + 1, 8), text)
                      for i, text in enumerate(('2/4', '3/5', '4/6'))]
            stream = data.build_stream(song, prefix, prefix[-1].beat)
            inputs = collate_stream([stream])
            twin = StreamingGroups(stream['_group_snapshot'], data.codec, song.clock, group, inputs, plan)
            ids = data.codec.encode_points(points)
            twin.read(ids, len(stream['input_ids']), len(stream['input_ids'])-1)
            paired = PARALLEL_INDEX['paired_sweep']
            assert twin.rows[-1][0, -1, paired] == 1
            rewrite = [*points[:2], EventPoint(points[-1].beat, '2/4')]
            twin.read(data.codec.encode_points(rewrite), len(stream['input_ids']), len(stream['input_ids'])-1)
            assert twin.rows[-1][0, -1, paired] == 0
            assert twin.rows[-1][0, -1, PARALLEL_INDEX['paired_turn']] == 1


if __name__ == '__main__':
    if len(sys.argv) == 2:
        check_relationships()
        check_model(Path(sys.argv[1]))
        extra = Path(sys.argv[1]) / 'parallel'
        extra.mkdir()
        check_model(extra, parallel_sweeps=True)
        print('Levare v2 group checks passed')
    else:
        # Release memory-mapped audio before Windows cleans up the directory.
        with TemporaryDirectory() as directory:
            subprocess.run([sys.executable, __file__, directory], check=True)
