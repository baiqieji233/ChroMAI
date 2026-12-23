"""CPU checks for paired training, candidate gradients and label isolation."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from maichart.composer_v2.model import ComposerV2Config, build_model
from maichart.composer_v2.stream_data import collate_stream
from maichart.composer_v2.train import _select_loss_positions
from maichart.levare import transitions
from maichart.levare.family import resolve_transitions
from maichart.levare.group_data import LevareV2Dataset
from maichart.levare.groups import KINDS
from check_levare_v2_contract import fixture


def check_matching():
    codec = SimpleNamespace(phase_id=2)
    rows = np.array([[0, 0, 125, 0], [0, 2, 120, 0], [0, 1, 120, 0]])

    def pairs(items, weights=(1., 1., 1.)):
        record = dict(labels=torch.tensor([2, 4, 9] * 3),
                      levare_group_weight=torch.tensor([*weights, 0.]))
        transitions.attach(record, items, codec)
        return record['levare_turns'][:, 3].tolist()

    assert pairs(rows) == [2, 1, 0]
    assert pairs(rows, (0., 1., 1.)) == [0, 0, 0]
    for col, value in ((0, -1), (0, 1), (2, 200), (3, 1)):
        other = rows.copy()
        other[0, col] = value
        assert not any(pairs(other))
    # A perfectly legitimate long repeat has no invented alternative.
    assert not any(pairs(np.array([[0, 0, 125, 0]] * 3)))


def check_coverage():
    # Padded prefixes and a different vocabulary order from the writer.
    positions = torch.tensor([2, 3, 4, 5, 9, 10, 11, 12])
    batch = dict(labels=torch.zeros(2, 7), loss_positions=positions,
                 levare_group_index=torch.tensor([[0, 0, 1, 1, 1, 2, 0]] * 2))
    kinds = torch.tensor([1, 2, 4])
    ids = torch.tensor([4, 1, 2, -1, -1])
    logits = torch.zeros(8, 5)
    logits[[3, 7], 4] = 1.
    delta = torch.zeros(2, 1, 3, 5)
    delta[0, 0, 1, 2] = 2.
    where = torch.tensor([[0, 4], [2, 6], [2, 2], [4, 4], [1, 1], [1, 1], [1, 1], [1, 1]])
    assert transitions.candidate_counts(batch, logits, (where, kinds), ids, delta).tolist() == [2, 2, 1, 1]
    where[5, 0] = 0
    assert transitions.candidate_counts(batch, logits, (where, kinds), ids, delta).tolist() == [1, 1, 0, 1]


def check_gradient():
    # Two events after a Tap pattern, differing only in the actual answer.
    batch = dict(labels=torch.tensor([[0, 1]]), levare_group_weight=torch.tensor([[1., 1., 0.]]),
                 levare_turns=torch.tensor([[[0, 1, 0, 2], [1, 1, 1, 1]]]))
    layer = torch.nn.Linear(2, 8 + len(KINDS), bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[8, 0] = layer.weight[9, 1] = 1.
    group = SimpleNamespace(write_action=layer)
    ranks = torch.zeros(1, 3, 4, requires_grad=True)
    codes = torch.tensor([[[[1., 0.], [0., 1.], [0., 0.]]] * 3], requires_grad=True)
    logits = torch.zeros(1, 2, len(KINDS), requires_grad=True)
    output = dict(prepared=(None, codes), turn_scores=ranks, choice=torch.zeros(1, 3, dtype=torch.long))

    def loss(b=batch, z=logits, out=output):
        return transitions.objective(group, b, z, out, torch.arange(len(KINDS)))

    cost = loss()
    a, b, r = torch.autograd.grad(cost, (logits, codes, ranks))
    # Opposite gradients, not a blanket "change" bias.
    assert a[0, 0, 0] < a[0, 0, 1] and a[0, 1, 1] < a[0, 1, 0]
    assert r[0, 0, 0] < r[0, 0, 1] and r[0, 1, 1] < r[0, 1, 0]
    assert b[0, 0, 1].abs().sum() > 0 and b[0, 1, 0].abs().sum() > 0
    assert not r[0, -1].count_nonzero()
    # Relabelling slots must leave the objective invariant.
    permuted = dict(output, prepared=(None, codes.flip(2)), choice=2-output['choice'])
    torch.testing.assert_close(loss(out=permuted), cost)
    assert loss(dict(batch, mechanics_rows=torch.tensor([True]))) == 0.
    assert loss(dict(batch, sample_weight=torch.tensor([0.]))) == 0.
    ignored = dict(batch, levare_turns=batch['levare_turns'].clone())
    ignored['levare_turns'][..., 1] = 0
    assert loss(ignored) == 0.
    # With only a repeat, no slot should be trained to force a turn.
    repeat = dict(batch, levare_turns=torch.tensor([[[0, 1, 0, 0], [1, 1, 0, 0]]]))
    grad, = torch.autograd.grad(loss(repeat), logits)
    assert (grad[..., 0] < grad[..., 1]).all()


def check_model(root):
    manifest = fixture(root)
    (root/'train.txt').write_text('&first=0\n&lv_5=12\n&inote_5=(150){16}'
        '1,2,3,4,5,6,7,8-4[8:1],1,2,1,2,1,2,1h[8:1],2,1,2,3,E\n', encoding='utf-8')
    with contextlib.redirect_stdout(io.StringIO()):
        data = LevareV2Dataset(manifest, cache_dir=root/'cache', audio_backend='native',
            max_tokens=512, landmark_actions=True, training_window_events=8,
            parallel_sweeps=True, author_context=True, transitions=True)
    cfg = ComposerV2Config(d_model=32, nhead=4, layers=1, dim_feedforward=64, audio_layers=1,
        song_layers=1, dropout=0., audio_backend='native', sequence_policy='continuous_events_v1',
        family='levare_v2', levare_action_grounding=True, levare_action_selection=True,
        max_tokens=512, levare_parallel_sweeps=True, levare_author_context=True, levare_local_norm=True)
    m = build_model(cfg, data.codec)
    assert 'turn_kind_ids' not in m.state_dict()
    m.levare_group.demonstrations = False
    m.auxiliary_scale = .25
    items = [data[j] for j in range(len(data))]
    assert any(item['levare_turns'][:, 3].any() for item in items)
    song = data.songs[0]
    facts = data._facts(song)
    times = song.clock.at_floats([float(p.beat) for p in song.points])
    allowed = np.ones(len(song.points), dtype=bool)
    marks = transitions.targets(song, facts, data.codec, times, allowed)
    # A regular run becomes a Slide. It must be identifiable even if
    # the loader splits just before the Slide.
    assert marks[7, :2].tolist() == [KINDS.index('tap'), KINDS.index('slide')]
    assert torch.cat([item['levare_turns'][:, 1] for item in items]).tolist() == (marks[:, 0] + 1).tolist()
    # A substituted prefix or an excluded event breaks this evidence.
    assert transitions.targets(song, facts, data.codec, times, allowed, begin=6)[1, 0] == -1
    allowed[6] = False
    assert transitions.targets(song, facts, data.codec, times, allowed)[7, 0] == -1
    for item in items:
        pos, _, actual, _ = item['levare_turns'].T
        assert torch.equal(item['labels'][pos], m.turn_kind_ids[actual])
    full = collate_stream(items)
    slim = full.copy()
    _select_loss_positions(slim)
    def compute(batch):
        torch.manual_seed(100)
        out = m(batch)
        return out, m.loss(out, batch)
    m.train()
    out, (loss, met) = compute(slim)
    extra = out['levare_transition_loss']
    assert extra > 0 and torch.isfinite(extra)
    # A direct caller using the dataset outside the trainer cannot accidentally
    # prime the writer with the answers to the candidate exercise.
    m.levare_group.demonstrations = True
    torch.testing.assert_close(compute(slim)[0]['logits'], out['logits'], rtol=0, atol=0)
    m.levare_group.demonstrations = False
    # A future label by itself cannot make the writer choose a new action.
    corrupt = dict(slim, levare_turns=slim['levare_turns'].clone())
    corrupt['levare_turns'][..., 1:] = 0
    changed, _ = compute(corrupt)
    torch.testing.assert_close(changed['logits'], out['logits'], rtol=0, atol=0)
    assert changed['levare_transition_loss'] == 0.
    torch.testing.assert_close(compute(full)[0]['levare_transition_loss'], extra)
    normal = {k: value for k, value in slim.items() if k != 'levare_turns'}
    plain, (regular, ref) = compute(normal)
    assert 'levare_transition_loss' not in plain
    torch.testing.assert_close(plain['logits'], out['logits'], rtol=0, atol=0)
    torch.testing.assert_close(met['token_loss'], ref['token_loss'])
    torch.testing.assert_close(loss, regular + .25 * .08 * extra)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    with torch.no_grad():
        evaluated = compute(slim)[0]
        assert 'levare_transition_loss' not in evaluated
        torch.testing.assert_close(evaluated['logits'], compute(normal)[0]['logits'], rtol=0, atol=0)
        measured = compute(dict(normal, levare_assess_turns=True))[0]
        torch.testing.assert_close(evaluated['logits'], measured['logits'], rtol=0, atol=0)
        assert measured['levare_candidate_deltas'].shape == (*full['levare_turns'].shape[:2], 3, 5)


if __name__ == '__main__' and len(sys.argv) == 2:
    torch.set_num_threads(1)
    torch.manual_seed(7)
    check_matching()
    check_coverage()
    check_gradient()
    for family, scale, scope in [('levare_v1', 1., 'all'), ('levare_v2', 0., 'all'),
                                  ('levare_v2', 1., 'levare_selection')]:
        try:
            resolve_transitions('on', family, 'finetune', scope, {}, scale, {})
        except ValueError:
            pass
        else:
            raise AssertionError('Incompatible training policy accepted')
    check_model(Path(sys.argv[1]))
    print('PASS: transition targets, paired gradients, packed CE, teacher isolation and unchanged inference')
elif __name__ == '__main__':
    # Windows releases the fixture's mapped audio when the child exits.
    with tempfile.TemporaryDirectory(prefix='levare_turns_') as folder:
        subprocess.run([sys.executable, __file__, folder], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'))
