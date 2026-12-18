"""CPU-only probes for Levare v2 targets and credit assignment. No training data needed."""
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from maichart.composer_v2.chart_dialect import _normalize_atom
from maichart.composer_v2.model import ComposerV2Config, build_model
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare import group_data
from maichart.levare.group_data import INDEX, observations
from maichart.levare.groups import ConfigurationGroups, LATENT
from maichart.tempo_clock import TempoClock


CLOCK = TempoClock([EventTempo(Fraction(0), 120)], 0.)


def check_chords():
    def rows(texts):
        return observations([EventPoint(Fraction(i, 8), s) for i, s in enumerate(texts)], CLOCK)

    pairs = rows(['1/8', '2/7', '3/6', '4/5'])
    np.testing.assert_array_equal(pairs, rows(['18', '27', '36', '45']))
    np.testing.assert_array_equal(pairs, rows(['8/1', '7/2', '6/3', '5/4']))
    assert pairs[:, INDEX['chord']].all()
    for i, event in enumerate(pairs):
        observed = {pad for pad in range(1, 9) if event[INDEX[f'pad_{pad}']]}
        assert observed == {1+i, 8-i}
    # Two simultaneous buttons alone give no unique single-hand traversal.
    for key in ('same_key', 'return_in_two', 'ring_continuation', 'turn_back', 'same_direction'):
        assert not pairs[:, INDEX[key]].any(), key
    assert rows(['1', '2', '3'])[-1, INDEX['ring_continuation']]


def check_parallel_sweeps():
    from maichart.levare.group_data import PARALLEL_INDEX as fields, PARALLEL_RELATIONS, WIDTH
    from maichart.levare.groups import expand_group_weights
    from types import SimpleNamespace

    def read(notes, spacing=Fraction(1, 8), *, extended=True):
        points = [EventPoint(i * spacing, text) for i, text in enumerate(notes.split())]
        return observations(points, CLOCK, parallel_sweeps=extended)

    same = '2/4 3/5 4/6'
    examples = {
        same: 'paired_sweep',
        '4/2 5/3 6/4': 'paired_sweep',
        '24 35 46': 'paired_sweep',
        '7/1 8/2 1/3': 'paired_sweep',
        '1/6 2/5 3/4': 'counter_sweep',
        '2/4 3/5 2/4': 'paired_turn',
        '2/6 3/6 4/6': 'anchored_sweep',
        '2/4 2/4 2/4': None,
        '1/5 3/7 4/8': None,   # The first link has two equally short matchings.
        '2/4 3/5 4/6h[8:1]': None,
        '2/4 3/5 4/6/8': None,
        '2/4 3 4/6': None,
    }
    for note, relation in examples.items():
        rows = read(note)
        assert not rows[:2, [fields[k] for k in PARALLEL_RELATIONS]].any()
        assert [k for k in PARALLEL_RELATIONS if rows[-1, fields[k]]] == ([relation] if relation else [])
        original = read(note, extended=False)
        np.testing.assert_array_equal(original, np.column_stack((rows[:, :WIDTH-1], rows[:, -1])))
        packed = group_data._pack(rows, parallel_sweeps=True)
        np.testing.assert_array_equal(rows, group_data._unpack(packed, parallel_sweeps=True))
    assert not read(same, Fraction(1))[-1, fields['paired_sweep']]
    np.testing.assert_array_equal(read(same), read('4/2 5/3 6/4'))
    np.testing.assert_array_equal(read(same)[:2], read('2/4 3/5 2/4')[:2])
    # Old weights produce the same initial hidden state and reference for the
    # same chart when extra columns are introduced with zero influence.
    old, new = ConfigurationGroups(32), ConfigurationGroups(32, parallel_sweeps=True)
    state = {f'levare_group.{k}': v for k, v in old.state_dict().items()}
    new.load_state_dict({k.removeprefix('levare_group.'): v for k, v in
                         expand_group_weights(state, SimpleNamespace(levare_group=new)).items()})
    raw = torch.from_numpy(read(same, extended=False)).float()[None]
    observed = torch.from_numpy(read(same)).float()[None]
    torch.testing.assert_close(old.encoder(raw), new.encoder(observed))
    weight = torch.ones(1, 3)
    torch.testing.assert_close(old._demonstration(raw, weight), new._demonstration(observed, weight))
    loss = new.recognize(new.encoder(observed))[0, -1, new.shapes.index('paired_sweep')]
    loss.backward()
    assert new.recognize.weight.grad[new.shapes.index('paired_sweep')].abs().sum() > 0

def check_slide_heads():
    def during_trace(text):
        events = [EventPoint(Fraction(0), '1-5[4:1]'), EventPoint(Fraction(3, 2), text)]
        row = observations(events, CLOCK)[-1]
        assert row[INDEX['tracing']] == 1, text
        return row

    for note in ('6', '6h[8:1]', 'Ch[8:1]', '6h[8:1]/2'):
        assert not during_trace(note)[INDEX['head_on_trace']], note
    for note in ('2-6[8:1]', '2V46[4:1]', '2-5-8[4:1]', '6h[8:1]/2-6[8:1]'):
        assert during_trace(note)[INDEX['head_on_trace']], note

    # The training dialect removes headless slides before tokenization. Bypass
    # only that tokenizer limitation so the native parser still reads ? and !
    # and the actual observation logic receives the headless trajectory.
    contact = group_data.contact
    for mark in ('?', '!'):
        raw = f'2{mark}-6[8:1]'
        assert _normalize_atom(raw) == (None, 'headless_slide')
        with patch.object(group_data, 'contact', lambda text: contact(text.replace(mark, ''))):
            try:
                row = during_trace(raw)
                assert row[INDEX['slide']] and not row[INDEX['head_on_trace']], raw
            finally:
                group_data._describe.cache_clear()


def check_weighted_objective():
    codec = StreamCodec.fit(['1', '2'])
    config = ComposerV2Config(d_model=32, nhead=4, layers=1, dim_feedforward=64,
                              audio_layers=1, song_layers=1, dropout=0., audio_backend='native',
                              sequence_policy='continuous_events_v1', family='levare_v2',
                              levare_action_grounding=True, levare_action_selection=True, max_tokens=256)
    model = build_model(config, codec).train()
    logits = torch.randn(1, 1, codec.vocab_size, requires_grad=True)
    auxiliary = torch.tensor(3., requires_grad=True)
    batch = dict(labels=torch.tensor([[codec.ids['P:1']]]), sample_weight=torch.tensor([.5]),
                 levare_plan_domain=torch.ones(1, 1, dtype=torch.bool))
    output = dict(logits=logits, levare_plan_loss=auxiliary, hand_prediction=())
    ce = .5 * F.cross_entropy(logits[0], batch['labels'][0])
    with patch('maichart.composer_v2.hand_plan.supervision', return_value=(torch.tensor(0.), torch.tensor(0.))):
        normal, reference = model.loss(output, batch)
        torch.testing.assert_close(normal, ce + .12 * auxiliary)
        model.auxiliary_scale = .25
        reduced, metrics = model.loss(output, batch)
        torch.testing.assert_close(metrics['full_strength_objective'], normal)
        torch.testing.assert_close(metrics['component_loss'], reference['component_loss'])
        expected, full_aux = torch.autograd.grad(normal, (logits, auxiliary))
        actual, small_aux = torch.autograd.grad(reduced, (logits, auxiliary))
        torch.testing.assert_close(expected, actual)
        torch.testing.assert_close(small_aux, .25 * full_aux)
        model.auxiliary_scale = 0.
        # Even a broken teacher must not contaminate CE via 0 * NaN, nor
        # can it get a zero gradient that would trigger AdamW weight decay.
        broken = dict(output, levare_plan_loss=auxiliary * float('nan'),
                      levare_group_loss=auxiliary, curve_rates=None)
        with patch('maichart.composer_v2.hand_plan.supervision', side_effect=AssertionError):
            only, metrics = model.loss(broken, batch)
        torch.testing.assert_close(only, ce)
        assert set(metrics) == {'loss', 'token_loss', 'component_loss', 'time_loss', 'phase_loss', 'token_count'}
        actual, unused = torch.autograd.grad(only, (logits, auxiliary), allow_unused=True)
        torch.testing.assert_close(actual, expected)
        assert unused is None
        model.eval()
        torch.testing.assert_close(model.loss(output, batch)[0], normal)


def check_selection_gradients():
    group = ConfigurationGroups(32)
    # Distinct proposals make sorting informative even when tied in score.
    proposals = torch.arange(3.).view(1, 1, 3, 1).repeat(1, 1, 1, LATENT).requires_grad_()
    for rank in ([0., 0., 0.], [-1., 1., 0.], [-1., 0., 1.]):
        scores = torch.tensor([[rank + [0.]]], requires_grad=True)
        chosen, slot = group._select(scores, proposals, {}, torch.zeros(1, 1, dtype=torch.long))
        winner = rank.index(max(rank))
        assert int(slot) == winner
        torch.testing.assert_close(chosen, .5 * proposals[:, :, winner])
        contents, ranking = torch.autograd.grad(chosen.sum(), (proposals, scores))
        expected = torch.zeros_like(contents)
        expected[:, :, winner] = .5
        torch.testing.assert_close(contents, expected)
        assert ranking.isfinite().all() and ranking[..., :3].abs().sum() > 0


def check_edit_targets():
    endings = ('3', '1/8', '1-5[8:1]', '1V35[4:1]', '1V35-8[4:1]')
    codec = StreamCodec.fit([*'12345678', *endings])
    config = ComposerV2Config(d_model=32, nhead=4, layers=1, dim_feedforward=64,
                              audio_layers=1, song_layers=1, dropout=0., audio_backend='native',
                              sequence_policy='continuous_events_v1', family='levare_v2',
                              levare_action_grounding=True, levare_action_selection=True, max_tokens=256)
    model = build_model(config, codec).eval()
    def check_batch(cases):
        # In eval the first query is at beat zero. Its deterministic draw
        # selects the last two events, leaving six available to the editor.
        inputs, labels, clocks, single_targets, full_targets = [], [], [], [], []
        for ending, ended in cases:
            points = [EventPoint(Fraction(i, 2), text) for i, text in enumerate([*'1234567', ending])]
            ids = [codec.tgt_id, *codec.encode_points(points)]
            if ended:
                ids.append(codec.eos_id)
            inputs.append(torch.tensor(ids[:-1]))
            labels.append(torch.tensor(ids[1:]))
            clocks.append(torch.tensor(codec.token_clocks(ids)[:-1]))
            single_targets.append(codec.ids['P:7'])
            if ending == '3':
                single_targets.append(codec.ids['P:3'])
            full_targets.extend(codec.encode_points(points[-2:]))
        batch = dict(input_ids=pad_sequence(inputs, batch_first=True, padding_value=codec.pad_id),
                     labels=pad_sequence(labels, batch_first=True, padding_value=-100),
                     token_beats=pad_sequence(clocks, batch_first=True),
                     levare_music_beats=torch.arange(4.)[None].expand(len(cases), -1),
                     levare_edit_example=[True] * len(cases))
        plan = dict(vectors=torch.zeros(len(cases), 4, 32), mask=torch.ones(len(cases), 4, dtype=torch.bool))
        losses = []

        def capture(logits, target, **kwargs):
            assert kwargs['reduction'] == 'none'
            # Derivatives w.r.t. individual loss entries give the exact
            # effective weights after all masking and normalization.
            cost = torch.zeros_like(target, dtype=torch.float32, requires_grad=True)
            losses.append((target, cost))
            return cost

        def read_editor(editor, *args, **kwargs):
            return torch.zeros(len(editor['loss_positions']), codec.vocab_size)

        with patch.object(F, 'cross_entropy', side_effect=capture), patch.object(model, 'decode', read_editor):
            loss = model._draft_training(batch, plan, {})
        assert len(losses) == 2, cases
        weights = torch.autograd.grad(loss, tuple(cost for _, cost in losses))
        single, full = [target[weight > 0].tolist() for (target, _), weight in zip(losses, weights)]
        assert single == single_targets, (cases, [codec.tokens[j] for j in single])
        assert codec.eos_id not in full and codec.pad_id not in full and -100 not in full, cases
        assert full.count(codec.event_end_id) == 2 * len(cases), cases
        assert full == full_targets, cases

    for ending in endings:
        for ended in (True, False):
            check_batch([(ending, ended)])
    # The same final event must retain its terminator with and without padding.
    # An EOS following it is a chart-level label and never part of the edit.
    check_batch([('3', True), ('1/8', False), ('1V35-8[4:1]', True)])
    check_batch([('1V35-8[4:1]', False), ('1/8', True), ('3', False)])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(19)
    check_chords()
    check_weighted_objective()
    check_parallel_sweeps()
    check_slide_heads()
    check_selection_gradients()
    check_edit_targets()
    print('PASS: chord observations, Slide heads, proposal gradients and editor targets')
