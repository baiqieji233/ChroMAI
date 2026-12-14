"""Causal next-decision checks and ordered aggregation on the musical timeline."""
from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np
import torch

from maichart.composer_v2.stream_codec import StreamCodec
from maichart.composer_v2.train import _select_loss_positions
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare import continuity
from maichart.levare.group_data import PARALLEL_INDEX as FIELD, PARALLEL_WIDTH
from maichart.levare.sections import (SectionIntent, ordered_section_sum, section_edges,
                                      section_event_density)
from maichart.tempo_clock import TempoClock


def recording():
    names = ['1', '2', '3', '4', '5', '1-5[4:1]', '3', '2', '6']
    beats = [F(i, 4) + F(1, 56) for i in range(8)] + [F(2)]
    points = [EventPoint(b, s) for b, s in zip(beats, names)]
    clock = TempoClock([EventTempo(F(0), 150)], .25)
    facts = np.zeros((len(points), PARALLEL_WIDTH))
    facts[:, FIELD['valid']] = 1
    codec = StreamCodec.fit(names, phases=beats)
    return SimpleNamespace(clock=clock, points=points), facts, codec


def approved(_, times):
    return np.ones(len(times))


def test_validation_witnesses_use_prior_events_across_cuts():
    song, facts, codec = recording()
    def marks(start, end, quality=approved):
        return continuity.markers(song, facts, codec, start, end, quality)
    whole = marks(0, 9)
    for k in range(1, len(whole)):
        assert torch.equal(torch.cat((marks(0, k), marks(k, 9))), whole)
    assert whole[5].tolist() == [codec.ids['N:tap'], 2, 1]
    assert whole[-1, 2] == 2
    song.points[5] = EventPoint(song.points[5].beat, '2')
    assert torch.equal(whole[:6], marks(0, 6))
    masked = marks(0, 6, lambda s, t: np.arange(len(t)) != 3)
    assert masked[5, 0] < 0 and masked[5, 2] == 0


def test_witness_skips_irregular_chords_and_tempos():
    seconds = np.arange(8) * .1
    roles = np.array([9, 3] * 4)
    valid = np.ones(8, bool)
    single = np.zeros(8, bool)
    read = continuity.previous_kind
    assert read(seconds, roles, single, valid)[4] == 9
    single[2] = True
    assert read(seconds, roles, single, valid)[4] < 0
    seconds[3] += .041
    assert read(seconds, roles, ~valid, valid)[4] < 0


def test_validation_decision_masks_and_whole_clock(compact):
    song, facts, codec = recording()
    marks = continuity.markers(song, facts, codec, 0, 9, approved)
    words = [codec.encode_points([point]) for point in song.points]
    labels = torch.tensor([[-100, *sum(words, []), -100]]*2)
    batch = dict(labels=labels, token_weights=torch.ones_like(labels).float(),
                 sample_weight=torch.tensor([1., 0.]))
    times = torch.nonzero(labels[0] == codec.at_id).flatten()
    kinds = torch.nonzero(labels[0] == codec.phase_id).flatten()+2
    # Reject a single time digit in the second group. Its type stays valid.
    batch['token_weights'][0, times[1]+1] = 0.
    if compact:
        _select_loss_positions(batch)
    loc = continuity.locate(batch, marks[None].expand(2, -1, -1), codec, 'cpu')
    scores = torch.nn.functional.one_hot(labels.clamp_min(0), codec.vocab_size).float()
    # Predict the right subdivision but a wrong integer. Separately choose
    # to continue a run of taps when the chart changes to a slide.
    scores[0, times[8]+1, codec.ids['NUM:9']] = 2.
    scores[0, kinds[5], codec.ids['N:tap']] = 2.
    if compact:
        scores = scores.flatten(0, 1)[batch['loss_positions']]
    r = continuity.summary(continuity.totals(batch, scores, loc))
    assert r['clock'] == dict(count=7, hits=6)
    assert r['clock_kept'] == dict(count=4, hits=4)
    assert r['clock_changed'] == dict(count=1, hits=0)
    assert r['shifted_grid'] == dict(count=6, hits=6)
    assert r['kind'] == dict(count=9, hits=8)
    assert r['kind_kept'] == dict(count=1, hits=1)
    assert r['kind_changed'] == dict(count=1, hits=0)
    assert r['clock_and_kind'] == dict(count=7, hits=5)


def test_musical_totals_follow_real_boundaries_and_gradients():
    x = torch.randn((2, 7, 4), generator=torch.Generator().manual_seed(81), requires_grad=True)
    valid = torch.arange(7)[None] < torch.tensor([[7], [4]])
    ids = torch.tensor([[0, 0, 0, 1, 2, 2, 3], [0, 1, 1, 1, 0, 0, 0]])
    batch = dict(levare_music_mask=valid, levare_music_section=ids)
    ends = section_edges(batch)
    assert ends.tolist() == [[0, 3, 4, 6, 7, 7, 7, 7], [0, 1, 4, 4, 4, 4, 4, 4]]
    z = ordered_section_sum(x, ends)
    exact = torch.stack([((ids == i)[..., None]*valid[..., None]*x.double()).sum(1)
                         for i in range(7)], 1)
    torch.testing.assert_close(z, exact.float(), rtol=0., atol=0.)
    direction = torch.linspace(-1., 1., z.numel()).reshape_as(z)
    observed = torch.autograd.grad(z, x, direction)[0]
    reference = torch.autograd.grad(exact, x, direction.double())[0]
    torch.testing.assert_close(observed, reference)
    assert not observed[~valid].count_nonzero()


def test_integrated_pressure_uses_real_sections_only():
    batch = dict(levare_music_section=torch.tensor([[0, 1, 1], [0, 1, 0]]),
                 levare_music_seconds=torch.tensor([[0., .75, 1.75], [0., .5, 0.]]),
                 levare_music_mask=torch.tensor([[True, True, True], [True, True, False]]))
    rates = torch.tensor([[2., 6., 5.], [1., 2., 0.]])
    widths = torch.tensor([[1., 1., .25], [1., 1., 0.]])
    reference = section_event_density(rates, widths, batch)
    batch['levare_section_edges'] = section_edges(batch)
    result = section_event_density(rates, widths, batch)
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(result[0].expm1(), torch.tensor([2., 7.75/1.5, 7.75/1.5]))


def test_temporal_references_are_merged_before_low_precision():
    from maichart.levare.responses import _offer, LIMIT, CHANNELS

    codec = StreamCodec.fit(['1'])
    early = codec._time(F(9))
    late = codec._time(F(19, 2))
    # Both historical answers propose beat 9. Opposite evidence must cancel
    # until the writer reaches the actual decision between 9 and 9+1/2.
    choices = [(early, 3/16), (late, -1/8), (late, -1/16)]
    rows = np.zeros((len(early), CHANNELS), dtype=np.float32)
    _offer(rows, 0, 0, early, choices, 0, codec)
    other = np.zeros_like(rows)
    _offer(other, 0, 0, late, choices[::-1], 0, codec)
    np.testing.assert_array_equal(rows, other)
    assert not rows[:-2, 1+LIMIT:].any()
    assert sorted(rows[-2, 1+LIMIT:3+LIMIT]) == [-3/16, 3/16]
    assert len(set(rows[-2, 1:3])) == 2
    # A final-token request from the incremental sampler has the same votes.
    last = np.zeros((1, CHANNELS), dtype=np.float32)
    _offer(last, len(early)-2, 0, early[:-1], choices, 0, codec)
    np.testing.assert_array_equal(rows[-2], last[0])


def test_gpu_repeated_profile_keeps_all_landmarks():
    ids = torch.zeros((2, 384), device='cuda', dtype=torch.long)
    ids[1, 310:350] = 1
    valid = torch.arange(384, device='cuda') < torch.tensor([[384], [350]], device='cuda')
    batch = dict(levare_music_mask=valid, levare_music_section=ids)
    ends = batch['levare_section_edges'] = section_edges(batch)
    assert ends[:, :3].tolist() == [[0, 384, 384], [0, 310, 350]]
    states = torch.randn(2, 384, 32, generator=torch.Generator().manual_seed(1)).to('cuda', torch.bfloat16)
    expected = torch.stack((states[0].double().sum(0), states[1,:310].double().sum(0))).float()
    torch.testing.assert_close(ordered_section_sum(states, ends)[:, 0], expected, rtol=0., atol=0.)
    module = SectionIntent().to('cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        reference = module(states, batch)
        for _ in range(5):
            assert torch.equal(reference, module(states, batch))


if __name__ == '__main__':
    test_validation_witnesses_use_prior_events_across_cuts()
    test_witness_skips_irregular_chords_and_tempos()
    for compact in (False, True):
        test_validation_decision_masks_and_whole_clock(compact)
    test_musical_totals_follow_real_boundaries_and_gradients()
    test_integrated_pressure_uses_real_sections_only()
    test_temporal_references_are_merged_before_low_precision()
    if torch.cuda.is_available():
        test_gpu_repeated_profile_keeps_all_landmarks()
    print('PASS: ordered music summaries, timing votes and validation of continuations and changes.')
