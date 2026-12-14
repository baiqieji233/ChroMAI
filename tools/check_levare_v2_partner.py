"""Verify that only the second actually written Tap reads a chord suggestion."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import torch

from check_levare_v2_music import sample
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.event_timing import EventPoint
from maichart.levare import partners, reprise, responses
from maichart.levare.group_data import observations


def test_pairs(extended=False):
    song, _ = sample()
    # Repeat an audible phrase 1.5 s later, inside the 180 BPM region.
    # Both copies now have matching acoustic probes after the tempo change.
    song.audio.mel[448:594] = song.audio.mel[298:444]
    strings = ('1/3', '2/4', '3/5', '4/6', '4', '6/8', '1h[8:1]/4', '1/7',
               '1/3', '4/7', '3b/5', '1/6', '2/4', '3/5', '4/6', '1/2/5',
               '2/6', '2-6[8:1]/4', '4/6', '6/8', '4/6', '2/7', '3/8', '1/4')
    pts = [EventPoint(Fraction(i, 2), s) for i, s in enumerate(strings)]
    codec = StreamCodec.fit(strings)
    rows = observations(pts, song.clock, parallel_sweeps=True)
    ds = SimpleNamespace(response=True, motion_reprise=True, partner=True, alignment=extended)
    full = reprise.table(ds, song, pts, rows, 0, len(pts))
    width = partners.columns(extended)
    matrix = full[:, -width-responses.WIDTH:-responses.WIDTH]
    assert matrix.shape == (len(pts), width) and np.max(matrix) > .01
    assert not np.diagonal(matrix[:, :64].reshape(-1, 8, 8), axis1=1, axis2=2).any()
    assert not matrix[:3].any()
    if extended:
        assert matrix[:, 64:].any()

    # Future chord shapes, gaps, phrase length and end of input never
    # decide a previously available vote. Test a real tempo switch too.
    for j in (5, 10, 13, 19):
        alt = pts[:j] + [EventPoint(pts[j].beat, '1'), EventPoint(pts[j].beat + 2, '2/7')]
        new = observations(alt, song.clock, parallel_sweeps=True)
        prefix = reprise.table(ds, song, alt, new, 0, len(alt))
        np.testing.assert_allclose(full[:j+1], prefix[:j+1], atol=.001)

    for cut in (0, 7, 16):
        ids = codec.encode_points(pts[cut:])
        item = dict(input_ids=torch.tensor([codec.tgt_id] + ids))
        partners.attach(item, codec, matrix[cut:])
        reference = item['levare_partner']
        assert reference.count_nonzero() > 0
        if extended:
            assert reference.shape[-1] == 16
            assert not (reference[:, :8].ne(0.).any(-1) & reference[:, 8:].ne(0.).any(-1)).any()
        actual = reference.abs().sum(-1) > 0
        assert (item['input_ids'][actual] == codec.ids['N:tap']).all()
        source = reprise.prefix(ds, song, pts[:cut], rows[:cut])
        mem = reprise.RepriseMemory(song.clock, source, motion=True, partner=True, alignment=extended, codec=codec)
        ctx = SimpleNamespace(codec=codec, ends=[0], landings=[None], reprise=mem)
        for step, token in enumerate(ids, 1):
            i = cut+len(ctx.ends)-1
            if token in codec.phases:
                mem.at(pts[i].beat)
                ctx.landings[-1] = True
            if token == codec.event_end_id:
                mem.append(pts[i].beat, rows[i], pts[i])
                ctx.ends.append(step)
                ctx.landings.append(None)
            out = partners.stream(ctx, ids[:step], 1, step, 'cpu')
            pred = out[0, 0] if out is not None else torch.zeros_like(reference[step])
            torch.testing.assert_close(pred, reference[step], rtol=0., atol=.001)
        replay = partners.stream(ctx, ids, 1, 0, 'cpu')
        torch.testing.assert_close(replay[0], reference, rtol=0., atol=.001)
        mem.pop()
        np.testing.assert_allclose(mem.pending_pair, matrix[-1], atol=.001)
        mem.at(pts[-1].beat + Fraction(1, 3))
        again = reprise.RepriseMemory(song.clock, reprise.prefix(ds, song, pts[:-1], rows[:-1]),
                                     motion=True, partner=True, alignment=extended, codec=codec)
        again.at(pts[-1].beat + Fraction(1, 3))
        np.testing.assert_allclose(mem.pending_pair, again.pending_pair, atol=.001)
    # Force an asymmetric matrix so that a hidden lookup of the next
    # (to-be-predicted) pad or reading the first pad too soon is detectable.
    cue = np.arange(64, dtype=np.float32)[None]
    for text in ('2/7', '2/4', '2/5/8', '1h[8:1]/4', '2-6[8:1]/4', '4'):
        ids = [codec.tgt_id] + codec.encode_points([EventPoint(Fraction(0), text)])
        item = dict(input_ids=torch.tensor(ids))
        partners.attach(item, codec, cue)
        votes = item['levare_partner']
        changed = votes.sum(-1).nonzero().flatten().tolist()
        if text.startswith('2/'):
            assert len(changed) == 1 and ids[changed[0]] == codec.ids['N:tap']
            assert votes[changed[0]].tolist() == list(range(8, 16))
            short = dict(input_ids=item['input_ids'][:changed[0]+1])
            partners.attach(short, codec, cue)
            torch.testing.assert_close(short['levare_partner'][-1], votes[changed[0]])
        else:
            assert not changed

    seconds, beats = np.arange(24) * .4, np.arange(24, dtype='d')
    # Evidence must vanish when the music is indistinguishable.
    music = np.ones((24, 4), dtype='f')/2
    values = reprise._read(seconds, beats, music, rows, motion=True, partner=True)
    assert np.max(np.abs(values[:, -partners.WIDTH:])) < 1.e-4
    # It starts neutral and can learn even on the first optimizer step.
    head = partners.PairReprise()
    signal = torch.tensor(matrix.astype('f'))
    assert not head(signal).any()
    head(signal).sum().backward()
    assert torch.isfinite(head.gain.grad) and head.gain.grad > 0


def test_alignment():
    from maichart.levare import relative_motion as motion
    n = 104
    rng = np.random.default_rng(7405)
    t = np.arange(n, dtype=np.float64)*.12
    ids = np.arange(n)
    earlier = (t[:, None] - t > .65)
    keys = 1 << rng.integers(0, 8, n)
    keys[4:8] = 1 << np.array([0, 1, 2, 3])  # regular sweep
    keys[8:12] = 1 << np.array([7, 4, 7, 4])  # regular alternation
    keys[23:27] = 1 << np.array([4, 1, 5, 6])
    keys[47:51] = 1 << np.array([6, 3, 7, 0])  # earlier four rotated by two
    prior = rng.random((n, n), dtype=np.float32)
    music = rng.random((n, n), dtype=np.float32)
    def read(pads, cue):
        return motion.sequence(prior, cue, earlier, t, ids, ids, (pads, np.ones(n, bool)),
                               motion.approach_history(t, pads))
    votes = read(keys, music)
    assert np.max(np.abs(votes)) > .02
    np.testing.assert_allclose(votes[[8, 12, 51]], 0., atol=1.e-6)
    np.testing.assert_allclose(read(keys, np.ones_like(music)), 0., atol=1.e-6)
    for sign, offset in ((1, 2), (1, 5), (-1, 3)):
        permutation = (sign*np.arange(8)+offset) % 8
        shifted = 1 << permutation[np.log2(keys).astype(int)]
        np.testing.assert_allclose(read(shifted, music)[:, permutation], votes, atol=1.e-5)
    alt = keys.copy()
    alt[39:] = 1
    np.testing.assert_allclose(read(alt, music)[:40], votes[:40], atol=1.e-6)


def test_complete_time():
    from maichart.composer_v2.writing_probe import _whole_times
    codec = StreamCodec.fit(['1', '2'], phases=[Fraction(1, 56)])
    words = [codec.encode_points([EventPoint(Fraction(i)+Fraction(1, 56), '1')])
             for i in (8, 11, 102, 150)]
    labels = torch.tensor([sum(words, [])] * 2)
    phases = torch.tensor([t.startswith('F:') for t in codec.tokens])
    batch = dict(labels=labels, input_ids=labels, sample_weight=torch.tensor([1., 0.]),
                 token_weights=torch.ones_like(labels, dtype=torch.float32))
    batch['token_weights'][0, 1] = 0.
    allowed, match = _whole_times(batch, codec, phases)
    scores = torch.nn.functional.one_hot(labels, len(codec.tokens)).float()
    assert allowed.sum() == 3
    assert match(scores).sum() == 3
    # Missing one integer digit fails the whole placement even though its
    # fractional part still matches. A layout error must not affect a time.
    scores[0, len(words[0])+1, codec.at_id] += 2.
    scores[0, len(words[0])+len(words[1])-2, codec.at_id] += 2.
    assert match(scores).sum() == 2
    scores[0, -len(words[-1])+words[-1].index(codec.phase_id)+1, codec.at_id] += 2.
    assert match(scores).sum() == 1


if __name__ == '__main__':
    test_pairs()
    test_pairs(True)
    test_alignment()
    test_complete_time()
    print('PASS: chord conditioning after the first Tap, causality, clock changes, retries and stream parity.')
