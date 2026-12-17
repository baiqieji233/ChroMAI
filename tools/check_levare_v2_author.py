"""CPU regressions for causal planning, timing, draft review and streaming replay."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import contextlib
import io
import subprocess
import sys

import numpy as np
import torch

from maichart.composer_v2.hand_timeline import N_HOLD, Timeline
from maichart.composer_v2.model import ComposerV2Config, build_model
from maichart.composer_v2.music_evidence import paired_music_features
from maichart.composer_v2.rhythm_structure import BeatProfile, local_evidence
from maichart.composer_v2.stream_data import collate_stream
from maichart.composer_v2.stream_generate import EventSampler
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare.author_context import COUNTS, STROKES, Sections, Journal
from maichart.levare.data import SWEEP, TURN, CHORD, HOLD, SLIDE, teacher_plan, _writer_pair
from maichart.levare.group_data import (HISTORY, PARALLEL_INDEX as FIELD, PARALLEL_WIDTH, History,
    LevareV2Dataset, StreamingGroups, observations, observe, _arrival_at, _pack, _unpack,
    STARTS, movement_starts)
from maichart.levare.sections import next_section_change
from maichart.levare.review import _native_replay, _targets, _tail_options
from maichart.tempo_clock import TempoClock
from check_levare_v2_contract import fixture


CLOCK = TempoClock([EventTempo(Fraction(0), 120), EventTempo(Fraction(6), 180)], 0.)
SECTIONS = Sections((0., 1., 2., 20.), (0, 0, 0), (0., 0., 1.))
AUTHOR_WEIGHTS = ('author.weight', 'arrival.weight', 'pair_action.weight', 'write_action.weight',
                  'pair_read.weight', 'pair_motion.0.weight',
                  'start_hint.weight', 'start_response.weight', 'start_prior.weight', 'start_clock.weight',
                  'masked_transition.2.weight', 'motion_hint.weight', 'stroke_response.weight')


def chart(text):
    return [EventPoint(Fraction(i, 4), atom) for i, atom in enumerate(text.split()) if atom != '_']


def facts(points):
    values = observations(points, CLOCK, parallel_sweeps=True, sections=SECTIONS)
    np.testing.assert_array_equal(values, _unpack(_pack(values, parallel_sweeps=True),
                                                   parallel_sweeps=True, author_context=True))
    return values


def check_contacts():
    for text, key in [('1/2 2/3 3/4', 'paired_sweep'), ('2/4 3/5 4/6h[8:1]', 'paired_sweep'),
                      ('7/1 8/2 1/3', 'paired_sweep'), ('2/4 3/5 2/4', 'paired_turn'),
                      ('2/6 3/6 4/6', 'anchored_sweep'), ('1/6 2/5 3/4', 'counter_sweep')]:
        rows = facts(chart(text))
        assert rows[-1, FIELD[key]] and rows[-1, FIELD['chord']], text
        np.testing.assert_array_equal(rows[:-1], facts(chart(text)[:-1]))
    assert not facts(chart('1/5 3/7 4/8'))[-1, FIELD['paired_sweep']]
    assert not facts(chart('2/4 3/5 4/6h[8:1] 5/7'))[-1, FIELD['paired_sweep']]
    for text in ('1 2 _ _ _ _ 3', '1 _ _ _ _ 2 3', '1 2 _ _ _ _ 1'):
        last = facts(chart(text))[-1]
        assert not any(last[FIELD[k]] for k in ('turn_back','return_in_two','ring_continuation'))
    rows = facts(chart('1h[4:1] 2 3 4 5 6 7'))
    assert rows[:, FIELD['release']].tolist() == [0, 0, 0, 0, 1, 0, 0]
    # The complete first section survives beyond the history window. Its
    # counts differ even with identical recent contacts and identical music.
    a = facts(chart('1-5[8:1] ' + '2 3 4 5 ' * 6))
    b = facts(chart('1 ' + '2 3 4 5 ' * 6))
    last_echo_slide = PARALLEL_WIDTH + 2 * len(COUNTS) + COUNTS.index('slides')
    assert a[-1, last_echo_slide] > b[-1, last_echo_slide] == 0
    state = History(journal=Journal(SECTIONS))
    for p in chart('1h[4:1]/3-7[2:1] 2 1 2 1 5h[8:1] 2 _ 3 4 6 _ _ 3 2 6 1'):
        stamp = _arrival_at(state, p.beat, CLOCK)
        state, row = observe(state, p, CLOCK, parallel_sweeps=True)
        assert stamp[1:] == [row[FIELD[k]] for k in ('seconds_gap','tempo','holding','waiting','tracing')]


def check_writer_roles():
    from maichart.composer_v2.stream_codec import StreamCodec
    from maichart.levare.groups import ConfigurationGroups, WRITER_WIDTH, writer_columns
    codec = StreamCodec.fit(['1', '1h[4:1]', '1>4[8:1]', '1<4[8:1]', '1V35[4:1]', '1v5[4:1]'])
    columns = writer_columns(codec, [codec.ids[k] for k in ('P:1','N:tap','N:slide','S:>','S:<','S:V','S:v')])
    silent = WRITER_WIDTH
    # Position, first type and subsequent type decisions are independent.
    assert columns[codec.ids['N:tap']].tolist() == [0, *([silent] * 6)]
    assert (columns[codec.ids['N:slide']] == silent).all()
    assert (columns[codec.at_id] == silent).all()
    first, more = columns[codec.ids['F:0']], columns[codec.end_note_id]
    assert len(set(first[1:3].tolist()+more[1:3].tolist()+[silent])) == 5
    assert len(set(columns[codec.ids['P:1'], 3:].tolist()+[silent])) == 5
    group = ConfigurationGroups(32, parallel_sweeps=True, author_context=True)
    group.updates.fill_(999)
    # A confident reader alone cannot promote common Tap over Hold/Slide.
    with torch.no_grad():
        group.action.weight.fill_(20.)
        assert not group._action_delta(torch.ones(1, 1, 32), torch.zeros(1, HISTORY, PARALLEL_WIDTH)).any()


def check_plans():
    pts = [EventPoint(p.beat/2, p.note_text) for p in chart('2/4 3/5 4/6 3/5 2/4 5h[4:1]/7-3[8:1]')]
    song = SimpleNamespace(points=pts, quality={}, clock=CLOCK, audio=SimpleNamespace(duration_sec=4.))
    audio = dict(levare_music_seconds=torch.arange(24)/16, levare_music_section=torch.zeros(24,dtype=torch.long),
                 levare_music_repeat=torch.arange(24), levare_music_repeat_score=torch.zeros(24))
    result = teacher_plan(song, audio, landmark_actions=True, group_rows=facts(pts))
    actions = result['levare_action_evidence']
    assert all(actions[0, i-1] for i in (CHORD,SWEEP)) and actions[3, TURN-1]
    assert all(actions[5, i-1] for i in (CHORD,HOLD,SLIDE))
    assert result['levare_section_target'][0, 3:].min() > 0
    from maichart.levare.data import _writer_supervision
    from maichart.levare.model import _where_cost
    from maichart.levare.selection import ActionSelector
    times = audio['levare_music_seconds']
    song.learning_role = 'full'
    song.quality = {'weight': 1.6}
    cached = teacher_plan(song, audio, landmark_actions=True, group_rows=facts(pts))
    fixed = _writer_supervision(song, times, cached)
    for name in ('levare_plan_weights', 'levare_action_evidence'):
        torch.testing.assert_close(fixed[name], result[name])
        torch.testing.assert_close(cached[name], result[name] * 1.6)
    truth = torch.stack([actions, fixed['levare_action_evidence']])
    observed = torch.stack([result['levare_action_observed'], fixed['levare_action_observed']])
    logits = torch.zeros_like(truth, requires_grad=True)
    occurrence = torch.zeros_like(logits, requires_grad=True)
    ActionSelector.loss(logits, occurrence, truth, observed, torch.tensor([1., 1.6])).backward()
    for x in (logits, occurrence):
        assert x.grad[0].abs().sum() > 0
        torch.testing.assert_close(x.grad[1], x.grad[0] * 1.6)
    song.quality['regions'] = [dict(start_sec=0., end_sec=.125, label='problem', reason='layout')]
    masked = _writer_supervision(song, times, cached)
    assert not masked['levare_plan_domain'][:2].any()
    assert not masked['levare_plan_weights'][cached['levare_plan_positions'] < 2].any()
    assert not masked['levare_action_observed'][:2].any()
    from maichart.levare.data import collate_evidence
    from maichart.levare.sections import SectionIntent
    for text in ('1 2 3 4', '1/3 2/4 3/5 4/6'):
        sequence = [EventPoint(p.beat/2, p.note_text) for p in chart(text)]
        subset = SimpleNamespace(points=sequence, quality={'regions':[
            dict(start_sec=0., end_sec=1/16, label='problem', reason='layout')]},
            clock=CLOCK, learning_role='full', audio=song.audio)
        raw = teacher_plan(subset, audio, landmark_actions=True, group_rows=facts(sequence),
                           protect_boundaries=True)
        after = _writer_supervision(subset, times, raw)
        assert SWEEP not in after['levare_plan_actions']
        assert not after['levare_plan_domain'][0] and after['levare_section_observed'][0]
        assembled = {}
        collate_evidence([fixed, after], assembled)
        assert assembled['levare_action_evidence_known'][0].all()
        assert not assembled['levare_action_evidence_known'][1, 1, SWEEP-1]
        assert assembled['levare_action_evidence_known'][1, 1, CHORD-1]
        assembled.update(levare_music_mask=torch.ones(2, len(times), dtype=torch.bool),
                         levare_music_section=torch.zeros(2, len(times), dtype=torch.long))
        profile = torch.ones_like(assembled['levare_section_target'], requires_grad=True)
        SectionIntent.loss(profile, assembled, torch.ones(2)).backward()
        assert profile.grad[1, 0, 0] != 0 and profile.grad[1, 0, 3] == 0
        logit = torch.zeros_like(assembled['levare_action_evidence'], requires_grad=True)
        present = torch.zeros_like(logit, requires_grad=True)
        ActionSelector.loss(logit, present, assembled['levare_action_evidence'],
                            assembled['levare_action_observed'], torch.ones(2),
                            assembled['levare_sweep_support'], assembled['levare_action_evidence_known']).backward()
        assert present.grad[1, 1, SWEEP-1] == 0 and present.grad[1, 1, CHORD-1] != 0

    positions = torch.tensor([[0, 0, 1, 0]])
    known = torch.tensor([[True, True, True, False]])
    labels = torch.tensor([[0, 1, 1, 0]])
    origins = torch.randn(1, 2, 2, requires_grad=True)
    repeated = origins[:, positions[0]]
    score = _where_cost(repeated, positions, labels, known)
    expected = -origins.log_softmax(1)[:, positions[0]].gather(2, labels[..., None]).squeeze(-1)
    torch.testing.assert_close(score, expected * known)
    torch.testing.assert_close(torch.autograd.grad(score.sum(), origins)[0],
                               torch.autograd.grad((expected * known).sum(), origins)[0])
    # A single demonstrated address costs zero, even with two simultaneous roles.
    assert _where_cost(repeated[:, :2], positions[:, :2], labels[:, :2], known[:, :2]).eq(0).all()
    profile = torch.tensor([[[1.],[1.],[3.],[2.],[2.],[0.]]])
    ids = torch.tensor([[0,0,1,2,2,0]])
    change = next_section_change(profile, ids, torch.tensor([[1,1,1,1,1,0]], dtype=torch.bool))
    assert change.flatten().tolist() == [2, 2, -1, 0, 0, 0]


def check_playing_options():
    def pattern(text, division, bpm=162):
        clock = TempoClock([EventTempo(Fraction(0), bpm)], 0.)
        points = [EventPoint(Fraction(4*i, division), s) for i,s in enumerate(text.split())]
        rows = observations(points, clock, parallel_sweeps=True, sections=SECTIONS)
        song = SimpleNamespace(points=points, quality={}, clock=clock, audio=SimpleNamespace(duration_sec=5.))
        audio = dict(levare_music_seconds=torch.arange(200)/40, levare_music_section=torch.zeros(200,dtype=torch.long),
                     levare_music_repeat=torch.arange(200), levare_music_repeat_score=torch.zeros(200))
        plan = teacher_plan(song, audio, landmark_actions=True, group_rows=rows)
        return rows, rows[:, -len(STROKES):], plan

    for pitches, index in (('87878787', 1), ('8717273', 2), ('57463524', 3), ('24354657', 3),
                           ('15263748', 3), ('37261584', 3)):
        rows, motions, plan = pattern(' '.join(pitches), 16)
        assert motions[3:, index].all() and not motions[:, 0].any(), pitches
        assert not rows[:, FIELD['paired_sweep']].any()
        assert not plan['levare_action_evidence'][:, [SWEEP-1, TURN-1]].any()
    assert not pattern('1 2 1', 32)[1][:, 1:4].any()
    assert pattern('1 2 3 2 1', 32)[2]['levare_action_evidence'][:, TURN-1].any()
    assert not pattern('1/5 3/7 5/1', 32)[0][:, FIELD['paired_sweep']].any()
    # Two identical paths. Their clocks, not the spellings of the pads,
    # distinguish the examples. The middle option is deliberately ambiguous.
    for text in ('5/7 4/6 3/5 2/4', '2/3 3/4 4/5 5/6 6/7', '1 2 3 4'):
        variants = [pattern(text, div) for div in (32, 16, 8)]
        sweep, separate = np.stack([m[-1, 4:6] for _,m,_ in variants]).T
        assert sweep[0] > sweep[1] > sweep[2] and separate[0] < separate[1] < separate[2]
        assert sweep[1] > .5 and separate[1] > .5
        assert sweep[0] > separate[0] and sweep[2] < separate[2]
        for rows, motion, plan in variants:
            if '/' in text:
                assert rows[-1, FIELD['paired_sweep']] and not motion[:, 1:4].any()
            else:
                assert motion[-1, 0] and not rows[-1, FIELD['paired_sweep']]
        assert variants[0][2]['levare_sweep_support'].max() > variants[-1][2]['levare_sweep_support'].max()
        assert variants[0][2]['levare_action_evidence'][:, SWEEP-1].any()
        assert not variants[-1][2]['levare_action_evidence'][:, SWEEP-1].any()
    # Same actual interval via two different subdivisions.
    np.testing.assert_array_equal(pattern('1 2 3', 32, 120)[1], pattern('1 2 3', 24, 160)[1])
    assert pattern('2/5 3/6 4/7 5h[8:1]/8', 24)[0][-1, FIELD['paired_sweep']]
    assert pattern('1/4 2/5 3/6 4>1[8:1]/7<4[8:1]', 24)[0][-1, FIELD['paired_sweep']]


def check_starts():
    from maichart.levare.groups import start_ranks
    # Two real starts tie one comparison and beat another. Unmarked,
    # unapproved and single-valued slices must not change the denominator.
    scores = torch.tensor([[[.8], [.8], [.2], [.8], [1.], [1.]],
                           [[.1], [.3], [.1], [.3], [.1], [.2]]])
    expected = torch.tensor([[1.5], [.5], [2.]])
    ranks = start_ranks(torch.stack((scores, 1.-scores)),
        torch.tensor([[[1], [0], [0], [1], [-1], [0]], [[1]] * 6]),
        torch.tensor([[1, 1, 1, 1, 1, 0], [1] * 6]))
    torch.testing.assert_close(ranks, expected)
    for text, key in [('1 2 3 4 5', 'adjacent_run'), ('7 6 7 6 7 6', 'two_key_trill'),
                      ('5 7 4 6 3 5 2 4', 'moving_trill'), ('5 4 5 3 5 2 5 1', 'pivot_trill'),
                      ('2/4 3/5 4/6 5/7', 'paired_sweep'), ('1/6 2/5 3/4', 'counter_sweep')]:
        values = facts(chart(text))
        approved = np.ones(len(values), dtype=bool)
        j = STARTS.index(key)
        origins = movement_starts(values, approved)
        assert origins[0, j] == 1 and (origins[:, j] == 1).sum() == 1, text
        # The witness may not be available at the end of a chart, or the
        # human may have excluded a crucial hit from movement supervision.
        assert origins[-1, j] == -1 and (movement_starts(values[:1], approved[:1]) < 0).all()
        approved[1] = False
        assert movement_starts(values, approved)[0, j] == -1
    assert (movement_starts(facts(chart('1 2 1')), [1]*3) != 1).all()
    for first in ('1', '6'):
        motions = facts(chart(first + ' 2 3 4'))
        assert movement_starts(motions, [0,1,1,1])[1, STARTS.index('adjacent_run')] == -1


def check_fractional_music():
    raw = np.zeros((8, 12), np.float32)
    raw[1, 9] = raw[2, 3] = raw[5, 3] = raw[5, 9] = 1
    centered = raw - raw.mean(1, keepdims=True)
    profile = BeatProfile(np.ones((8, 2), np.float32), centered / np.maximum(
        1.e-5, np.linalg.norm(centered, axis=1, keepdims=True)), raw)
    x = [4.5, 5.25, 5.75, 6.]
    pair = paired_music_features(profile, x, 3.5, start=5., end=6.)
    local = local_evidence(profile, x, 3.5, start=5., end=6.)
    assert pair[[0,-1]].sum() == local[[0,-1]].sum() == 0
    assert (local[1:3, 5:7] == 1).all()
    np.testing.assert_allclose(pair[1:3, 33:45], 0., atol=1.e-6)


def check_tail_repair():
    from maichart.composer_v2.generate import _new_guard
    tempo = [EventTempo(Fraction(0), 220)]
    def guard():
        return _new_guard(tempo, 0., 10., guard_options=dict(enabled=True, threshold_ms=200.))
    points = [EventPoint(Fraction(i+2), v) for i,v in enumerate(
        ('8<4[4:1]', '4>8[4:1]', '8<4[4:1]', '8>4[4:1]', '8<4[4:1]', '8>4[4:1]', '8'))]
    _, conflicts = _native_replay(points, guard)
    assert len(conflicts) == 1
    options = list(_tail_options(points, (1,3), conflicts))
    assert len(options) == 2
    assert not list(_tail_options(points, (3,), conflicts))
    accepted = []
    for option in options:
        assert option[:1] == points[:1] and option[2:] == points[2:]
        candidate, remaining = _native_replay(option, guard, conflicts)
        if candidate is not None and not remaining:
            accepted.append(option[1].note_text)
    assert accepted == ['4>1[4:1]'], accepted


def check_model(root, preparation=False, reprise=False, phrasing=False, motion=False, interval=False, response=False, partner=False, alignment=False):
    manifest = fixture(root)
    if reprise:
        import wave
        # Varying timbre makes the post-timing read observable.
        t = np.arange(12*24000) / 24000.
        x = np.sin(2*np.pi*(180*t + 84*t*t)) * np.sin(5*t)
        with wave.open(str(root/'train.wav'), 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'PCM'))
            audio.writeframes((x*16000).astype('<i2').tobytes())
    (root/'train.txt').write_text('&first=0\n&lv_5=12\n&inote_5=(120){16}'
        '1h[4:1],2,3,4,2/4,3/5,4/6,3/5,2/4,3-7[8:1],8,5,6,7,8,1,'
        '2,3,4,5,6,7,8,1,E\n', encoding='utf-8')
    with contextlib.redirect_stdout(io.StringIO()):
        data = LevareV2Dataset(manifest, cache_dir=root/'cache', audio_backend='native',
            max_tokens=512, landmark_actions=True, training_window_events=8,
            parallel_sweeps=True, author_context=True, preparation=preparation, reprise=reprise, phrasing=phrasing,
            motion_reprise=motion, interval=interval, response=response, partner=partner, alignment=alignment)
    config = ComposerV2Config(d_model=32, nhead=4, layers=2, dim_feedforward=64, audio_layers=1,
        song_layers=1, dropout=0., audio_backend='native', sequence_policy='continuous_events_v1',
        family='levare_v2', levare_action_grounding=True, levare_action_selection=True,
        max_tokens=512, levare_parallel_sweeps=True, levare_author_context=True, levare_local_norm=True,
        levare_preparation=preparation, levare_reprise=reprise, levare_phrasing=phrasing,
        levare_motion_reprise=motion, levare_interval=interval, levare_response=response, levare_partner=partner,
        levare_alignment=alignment)
    codec, song = data.codec, data.songs[0]
    target = chart('1h[2:1]/3 3/1h[4:2] 1h[4:1]/3')
    material = data.build_stream(song, [], Fraction(0), training=True, target=target)
    assert material['levare_material_ids'].tolist() == [1, 1, 2]
    assert 'levare_starts' not in data.build_stream(song, [], Fraction(0))
    for division in (32, 16, 8):
        pts = [EventPoint(Fraction(4*i, division), k) for i,k in enumerate('1234')]
        view = data.build_stream(song, [], Fraction(0), training=True, target=pts)
        sample = SimpleNamespace(points=pts, quality={}, clock=song.clock, learning_role='full')
        assert (_writer_pair(view, sample, codec, 0, len(pts), 1) is not None) == (division == 32)
    starts = torch.cat([data[i]['levare_starts'] for i in range(len(data))])
    expected = movement_starts(data._facts(song), np.ones(len(song.points), dtype=bool))
    np.testing.assert_array_equal(starts, expected)
    model = build_model(config, codec)
    group = model.levare_group
    batch = collate_stream([data[0], data[1]])
    if not (preparation or reprise):
        # The owner must not learn that an excluded landmark is a negative
        # through either the pointer normalizer or the change budget.
        model.train()
        allowed = batch['levare_plan_domain'].clone()
        allowed[:, 2::3] = False
        masked = dict(batch, levare_plan_domain=allowed,
                      levare_plan_mask=batch['levare_plan_mask'] & allowed.gather(1, batch['levare_plan_positions']))
        cache = model.encode_audio(masked)
        cost = model(masked, audio_cache=cache)['levare_plan_loss']
        grad, = torch.autograd.grad(cost, cache['levare_plan']['ops'])
        assert grad[allowed].abs().sum() > 0 and not grad[~allowed].count_nonzero()
        # Turning the two demonstrations off leaves group targets intact.
        # Under matched draws it agrees with the fully annealed writer.
        group.demonstrations = False
        group.progress = 0.
        torch.manual_seed(41)
        without = model(batch)
        group.demonstrations = True
        group.progress = 1.
        torch.manual_seed(41)
        end = model(batch)
        torch.testing.assert_close(without['logits'], end['logits'])
        assert without['levare_group_loss'] > 0. and without['levare_plan_loss'] > 0.
    group.progress = 1.
    model.train()
    outputs = model(batch)
    model.loss(outputs, batch)[0].backward()
    if interval:
        assert outputs['levare_interval_loss'] > 0
        for name in ('gain', 'context.weight', 'hear.0.weight', 'query.0.weight', 'compare.2.weight'):
            value = group.interval.get_parameter(name).grad
            assert value is not None and torch.isfinite(value).all() and value.abs().sum() > 0, name
        with torch.no_grad():
            group.interval.gain.fill_(.04)
    if response or interval and reprise:
        # Compare live and teacher-forced replay with signed timing votes
        # active, including a fresh history at a nonzero cursor.
        assert group.response.gain.grad is not None
        assert torch.isfinite(group.response.gain.grad).all()
        with torch.no_grad():
            group.response.gain.fill_(.025)
    if partner:
        assert group.partner.gain.grad is not None
        with torch.no_grad():
            group.partner.gain.fill_(.05)
            if alignment:
                assert group.alignment.gain.grad is not None
                group.alignment.gain.fill_(.05)
    if reprise:
        grad = group.reprise.slopes.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        with torch.no_grad():
            group.reprise.slopes.fill_(.025)
    if motion:
        grad = group.motion_reprise.gain.grad
        assert grad is not None and torch.isfinite(grad) and grad.abs() > 0
        with torch.no_grad():
            group.motion_reprise.gain.fill_(.03)
    if phrasing:
        for name in ('perform.clock.0.weight', 'perform.sound.weight', 'perform.context.weight',
                     'perform.output.weight', 'time.weight', 'prepare.weight', 'arrival.weight', 'action.weight',
                     'articulate.weight'):
            grad = group.phrasing.get_parameter(name).grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
        with torch.no_grad():
            group.phrasing.updates.fill_(2)
            for layer in (group.phrasing.time, group.phrasing.prepare, group.phrasing.arrival,
                          group.phrasing.action, group.phrasing.articulate):
                layer.weight.normal_(0., .1)
    if preparation:
        assert outputs['levare_pressure_mass'] > 0
        for name in ('predict.0.weight', 'translate.weight', 'reply.weight', 'write.weight'):
            grad = group.preparation.get_parameter(name).grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    for k in AUTHOR_WEIGHTS:
        grad = group.get_parameter(k).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, k
    # During early teaching the demonstrator may instruct only a local
    # output. It cannot leave future actions in the autoregressive prefix.
    with torch.no_grad():
        group.progress = 0.
        group.write.weight.normal_(0, .1)
        group.write_action.weight.normal_(0, .1)
        plan = model.encode_audio(batch)['levare_plan']
        guided = group(batch, plan, learn=True)
        main, causal = guided['delta'], guided['causal']
        torch.testing.assert_close(main[..., :32], causal[..., :32], rtol=0., atol=0.)
        torch.testing.assert_close(main[:, ::2], causal[:, ::2], rtol=0., atol=0.)
        assert (main[..., 32:] != causal[..., 32:]).any()
        group.progress = 1.
    model.eval()
    with torch.inference_mode():
        # New projections must not be zero in a causal influence test.
        for k in (*AUTHOR_WEIGHTS, 'write.weight'):
            group.get_parameter(k).normal_(0, .1)
        group.updates.fill_(64)
        if preparation:
            group.preparation.updates.fill_(1)
            group.preparation.translate.weight.normal_(0, .15)
            group.preparation.write.weight.normal_(0, .05)
        events, beats, valid, *_ = model._draft_events(batch)
        for i, (s,b) in enumerate(data.windows[:2]):
            pts = data.songs[s].points[b:data.ranges[i]]
            torch.testing.assert_close(beats[i, valid[i]], torch.tensor([float(p.beat) for p in pts]))
            torch.testing.assert_close(events[i, valid[i]], model._embed_groups(
                [codec.encode_points([p]) for p in pts])[0])
        def read(text, beat=0):
            return model._embed_groups([codec.encode_points([EventPoint(Fraction(beat), text)])])
        assert not torch.allclose(read('1-5[8:1]'), read('5-1[8:1]'))
        assert not torch.allclose(read('1-5[8:1]/2-6[8:1]'), read('1-6[8:1]/2-5[8:1]'))
        torch.testing.assert_close(read('1-5[8:1]/2-6[8:1]'), read('2-6[8:1]/1-5[8:1]'))
        torch.testing.assert_close(read('1-5[8:1]'), read('1-5[8:1]', 7))
        normal = model(batch)
        if phrasing:
            poisoned = model(dict(batch, levare_pulse_target=torch.zeros_like(batch['levare_pulse_target'])))
            torch.testing.assert_close(normal['logits'], poisoned['logits'], rtol=0, atol=0)
            torch.testing.assert_close(normal['levare_group_choices'], poisoned['levare_group_choices'])
        if preparation:
            altered = model(dict(batch, levare_prep_target=torch.zeros_like(batch['levare_prep_target']),
                                   levare_prep_response=torch.zeros_like(batch['levare_prep_response'])))
            torch.testing.assert_close(normal['logits'], altered['logits'], rtol=0, atol=0)
            torch.testing.assert_close(normal['levare_group_choices'], altered['levare_group_choices'])
            group.preparation.translate.weight.zero_()
            group.preparation.write.weight.zero_()
            muted = model(batch)
            assert (normal['logits'] - muted['logits']).abs().max() > .00001
            group.preparation.translate.weight.normal_(0, .15)
            group.preparation.write.weight.normal_(0, .05)
            normal = model(batch)
        # Removing all future labels must leave every test-time logit alone.
        unseen = model(dict(batch, levare_starts=torch.full_like(batch['levare_starts'], -1)))
        torch.testing.assert_close(normal['logits'], unseen['logits'], rtol=0., atol=0.)
        torch.testing.assert_close(normal['levare_group_choices'], unseen['levare_group_choices'])
        assert normal['levare_start_ranks'][-1].sum() > 0 and not unseen['levare_start_ranks'].any()
        fast = model(dict(batch, levare_score_only=True))
        for key in ('logits', 'levare_group_choices', 'levare_group_loss'):
            torch.testing.assert_close(normal[key], fast[key], rtol=0, atol=0)
        assert 'levare_editor_loss' in normal and 'levare_editor_loss' not in fast
        predictions = dict(rewrite=[.9, .1, .1], priority=[.9, .1, .1], partners=[2, 0, 0])
        assert all(why != 'learned_pair' for _, _, why in _targets(
            song.points[:3], [1., 2., 7.], {}, None, predictions))
        predictions['rewrite'][2] = .92
        assert any(why == 'learned_pair' for _, _, why in _targets(
            song.points[:3], [1., 2., 7.], {}, None, predictions))
        timeline = Timeline(codec, song.clock, target_cursor=0, retain_occupation=True)
        length = int(batch['token_mask'][0].sum())
        hand = timeline.extend(batch['input_ids'][0, :length].tolist())
        heads = torch.where(batch['input_ids'][0] == codec.at_id)[0]
        assert hand[heads[1], N_HOLD] == 1 and hand[heads[5], N_HOLD] == 0
        torch.testing.assert_close(torch.tensor(hand), batch['hand_timeline'][0, :length])

        prefix = song.points[:1]
        target = song.points[1:14]
        stream = data.build_stream(song, prefix, prefix[-1].beat)
        assert 'levare_prep_target' not in stream and 'levare_prep_response' not in stream
        inputs = dict(collate_stream([stream]), intent_seed=357)
        audio = model.encode_audio(inputs)
        plan = audio['levare_plan']
        local = audio['local'][audio['local_mask']]
        torch.testing.assert_close(local.mean(-1), torch.zeros_like(local[..., 0]), atol=1e-5, rtol=0.)
        assert local.square().mean(-1).max() < 1.0001
        direct = data.build_stream(song, prefix, prefix[-1].beat, training=True, target=target)
        check = dict(collate_stream([direct]), intent_seed=357)
        full = model.group_signal(check, {'levare_plan': plan}, 0, check['input_ids'].size(1))
        size = len(stream['input_ids'])
        def make():
            return StreamingGroups(stream['_group_snapshot'], codec, song.clock, group, inputs, plan,
                                   reprise_prefix=stream.get('_reprise_prefix'))
        steps = make()
        tokens = codec.encode_points(target)
        # Compare every token, including the time between [AT] and F:.
        for n in range(len(tokens)):
            step = steps.read(tokens[:n], size, size+n-1)
            torch.testing.assert_close(step[:, -1], full[:, size+n-1], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(steps.read(tokens[:-1], size, 0), full, atol=2e-6, rtol=2e-5)
        for tail in (target[:5], [*target[:5], EventPoint(Fraction(2), '2/4')], target):
            alt = codec.encode_points(tail)
            for n in (len(alt), len(alt)-2, 3, len(alt)):
                torch.testing.assert_close(steps.read(alt[:n], size, 0), make().read(alt[:n], size, 0),
                                           rtol=0, atol=0)
        # Changing the next timing must have no effect *before* its F:.
        future = check['levare_landing'].clone()
        future[:, 0, 1:] += 5.
        modified = model.group_signal(dict(check, levare_landing=future), {'levare_plan': plan}, 0, full.size(1))
        first_phase = next(i for i,k in enumerate(tokens) if k in codec.phases) + size
        torch.testing.assert_close(full[:, :first_phase], modified[:, :first_phase], rtol=0, atol=0)
        assert (modified[:, first_phase] - full[:, first_phase]).abs().max() > 0
        # Same history, same audio, one complete batched read vs real AR decoding.
        args = SimpleNamespace(temperature=1., top_p=.95, candidates=1)
        sampler = EventSampler(model, data, song, prefix, torch.device('cpu'), torch.Generator(), args,
                               intent_options=dict(intent_seed=357))
        assert sampler.prefix == check['input_ids'][0, :size].tolist()
        logits = model.decode(check, model.encode_audio(check), incremental=False)
        if response or interval and reprise:
            # A movement advice change only needs a readout. A change to
            # the actual transformer input must still pay for a full decode.
            from unittest.mock import patch
            from maichart.composer_v2.writing_probe import compare_reader
            cache = model.encode_audio(check)
            current = group(check, cache['levare_plan'])
            cache['configuration_groups'] = current
            normal, score = compare_reader(model, check, cache)
            torch.testing.assert_close(normal, logits, rtol=0, atol=0)
            edited = current['delta'].clone()
            edited[..., model.config.d_model:] += .25
            for change, passes in ((dict(mute_time_reprise=True), 0),
                    (dict(mute_partner=True), 0),
                    (dict(mute_alignment=True), 0),
                    (dict(configuration_groups=dict(current, delta=edited)), 0),
                    (dict(configuration_groups=dict(current, delta=edited + .05)), 1)):
                expected = model.decode(check, {**cache, **change}, incremental=False)
                with patch.object(model, 'decode', wraps=model.decode) as calls:
                    result = score(change)
                    assert calls.call_count == passes
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
            assert not torch.equal(normal, expected)
        for n in range(len(tokens)):
            streamed = sampler._logits(tokens[:n])
            torch.testing.assert_close(streamed, logits[0, size+n-1], rtol=1.e-4, atol=3.e-5)


def check_voluntary_changes():
    from unittest.mock import patch
    from maichart.composer_v2.generate import _new_guard
    from maichart.composer_v2.stream_codec import StreamCodec
    from maichart.levare import review

    tempo = [EventTempo(0, 240.)]
    song = SimpleNamespace(clock=TempoClock(tempo, 0.), audio=SimpleNamespace(duration_sec=4.))
    def guard():
        return _new_guard(tempo, 0., 4.)
    points = [EventPoint(Fraction(1), '5/7'), EventPoint(Fraction(9, 8), '8')]
    changed = [EventPoint(Fraction(1), '5/8'), points[1]]
    # The untouched next hit is only 31.25 ms later. Its static warning
    # still does not reject a manual first draft, but an edit cannot add it.
    old, _ = _native_replay(points, guard)
    trial, findings = _native_replay(changed, guard)
    assert trial is not None and not findings and not old.review_findings
    assert any(entry[0] == 'miacode_Overlap' for entry in trial.review_findings)
    def motion(candidate, *unused, **kwargs):
        return ({.25: 4.} if candidate == points else {}), 0., True
    with patch.object(review, '_motion', motion), patch.object(review, 'timing_evidence', return_value=1.), \
         patch.object(review, '_variants', return_value=[(changed, 'tap_relocation')]):
        result, _, report = review.review(points, old, codec=StreamCodec.fit(['1']), song=song, tempo=tempo,
            end_beat=Fraction(8), new_guard=guard, inspect=lambda _: {}, infill=None,
            bypassed_events=[], max_transactions=1, model_attempts=0)
    assert result == points and report['transactions'][0]['new_hard_rejections'] == 1


def check_ending():
    from maichart.composer_v2.gap_recovery import MusicGapRecovery
    stamps = np.arange(0., 90., .01)
    audible = (stamps >= 32.) & (stamps < 80.)
    audio = SimpleNamespace(duration_sec=90., mel_times_sec=stamps,
                            mel=np.column_stack((audible, audible)).astype(np.float32))
    song = SimpleNamespace(clock=CLOCK, audio=audio)
    test = MusicGapRecovery(song, end_only=True)
    end = test._beat(90.)
    after = test._beat(25.)
    assert test.window(after, None, end, 0.) is None  # no supporting curve
    def curve(rate):
        test.set_curve(dict(points=[dict(time_sec=t, event_rate=rate) for t in (0., 90.)]))
    curve(0.)
    assert test.window(after, None, end, 0.) is None
    curve(4.)
    begin, stop = test.window(after, None, end, 0.)
    assert 31.99 < CLOCK.at(begin) <= 32. < CLOCK.at(stop) <= 36.
    assert test.window(after, test._beat(68.), end, 0.) is None  # intentional gap
    assert test.window(after, test._beat(68.), end, 0., numeric_retry=True) is not None
    assert test.window(after, test._beat(33.), end, 0., numeric_retry=True) is None
    assert test.window(after, test._beat(68.), end, 67., numeric_retry=True) is None
    assert test.window(after, None, test._beat(55.), 0.) is None  # local edit
    assert test.window(after, None, end, 79.) is None  # sustained action
    assert test.window(test._beat(77.), None, end, 0.) is None  # fading out
    test.runs, test.ends = [(32., 35.)], [35.]
    assert test.window(after, None, end, 0.) is None  # isolated accent

    # Loud music much later confirms that EOS was premature. It must not
    # force the decoder to skip a much quieter but active introduction.
    loud = (stamps >= 51.) & (stamps < 85.)
    quiet = (stamps >= 28.) & (stamps < 46.)
    audio.mel = np.column_stack((loud + quiet * .06, loud * 4. + quiet * .8)).astype(np.float32)
    test = MusicGapRecovery(song, end_only=True)
    curve(3.)
    lower, upper = test.window(after, None, end, 0.)
    assert 27.99 < CLOCK.at(lower) <= 28. < 51. < CLOCK.at(upper)
    assert test.window(after, test._beat(72.), end, 0.) is None
    constrained, _ = test.window(after, None, end, 48.)
    assert 50.99 < CLOCK.at(constrained) <= 51.
    test.set_curve(dict(points=[dict(time_sec=t, event_rate=r) for t, r in
                                ((0., 0.), (50., 0.), (51., 4.), (90., 4.))]))
    constrained, _ = test.window(after, None, end, 0.)
    assert 50.99 < CLOCK.at(constrained) <= 51.
    test.runs = test.ends = []
    assert test.window(after, None, end, 0.) is None


if __name__ == '__main__' and len(sys.argv) == 2:
    torch.set_num_threads(1)
    torch.manual_seed(51)
    check_contacts()
    check_writer_roles()
    check_plans()
    check_playing_options()
    check_starts()
    check_fractional_music()
    check_tail_repair()
    check_voluntary_changes()
    check_ending()
    check_model(Path(sys.argv[1]))
    check_model(Path(sys.argv[1]), True)
    check_model(Path(sys.argv[1]), True, True)
    check_model(Path(sys.argv[1]), True, True, True)
    check_model(Path(sys.argv[1]), True, True, True, True)
    check_model(Path(sys.argv[1]), True, True, True, True, True)
    check_model(Path(sys.argv[1]), True, True, response=True)
    check_model(Path(sys.argv[1]), True, True, motion=True, response=True)
    check_model(Path(sys.argv[1]), True, True, motion=True, response=True, partner=True)
    check_model(Path(sys.argv[1]), True, True, True, True, True, partner=True, alignment=True)
    print('PASS: author history, pre/post-time causality, replay, scoring and draft clocks')
elif __name__ == '__main__':
    # Release any memory-mapped audio handles before Windows removes the cache.
    with TemporaryDirectory() as temp:
        subprocess.run([sys.executable, '-B', __file__, temp], check=True)
