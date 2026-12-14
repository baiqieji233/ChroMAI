"""Exercise musical reads, target isolation and calibration without private songs."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from maichart.composer_v2.defaults import resolve_music_learning
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare import phrasing, reprise
from maichart.levare.data import _quality_curve
from maichart.levare.group_data import PARALLEL_INDEX as I, PARALLEL_WIDTH, observations
from maichart.levare.groups import WRITER_WIDTH
from maichart.tempo_clock import TempoClock


def sample():
    clock = TempoClock([EventTempo(Fraction(0), 120), EventTempo(Fraction(5), 180)], .12)
    times = np.arange(1100) / 100.
    # A timbre followed by a different answer, then the original returns.
    rng = np.random.default_rng(113)
    mel = rng.uniform(.1, .4, (1100, 98)).astype('f')
    mel[400:640] = mel[50:290]
    audio = SimpleNamespace(duration_sec=11., mel_times_sec=times, mel=mel,
                            identity={'audio_sha256': 'fixture'})
    points = [EventPoint(Fraction(i, 2), k) for i, k in enumerate(
        ('1', '2', '4/5', '2h[8:1]', '1-5[8:1]', '2', 'A3', '4', '1', '2',
         '7-3[4:1]', '8', '7', '6', '4/6', '5/3', '8', '1', '8', '7'))]
    facts = observations(points, clock, parallel_sweeps=True)
    song = SimpleNamespace(points=points, clock=clock, audio=audio, quality={}, learning_role='full',
                           chart_sha256='first', difficulty=5)
    return song, facts


def check_history(path):
    song, rows = sample()
    data = SimpleNamespace(cache_dir=path, group_schema='test')
    pts, n = song.points, len(rows)
    full = reprise.table(data, song, pts, rows, 0, n)
    assert np.abs(full[:, :-1]).max() > .001
    np.testing.assert_array_equal(reprise.table(data, song, pts, rows, 7, 13), full[7:13])
    # Mutating all future layouts AND moving subsequent times cannot change
    # the read at this landing. The target kind is not an input.
    for i in (0, 1, 7, 13, 18):
        future = pts[:i] + [EventPoint(p.beat + (0 if j == 0 else 3), '2/7')
                            for j, p in enumerate(pts[i:])]
        changed = observations(future, song.clock, parallel_sweeps=True)
        np.testing.assert_allclose(reprise.table(data, song, future, changed, 0, n)[:i+1],
                                   full[:i+1], atol=5.e-4)
    # Splitting a chart or re-reading a candidate does not add evidence.
    source = reprise.prefix(data, song, pts[:6], rows[:6])
    a, b = (reprise.RepriseMemory(song.clock, source) for _ in range(2))
    first = b.at(pts[6].beat)
    for i in range(6, n):
        np.testing.assert_allclose(a.at(pts[i].beat), full[i], atol=5.e-4)
        a.append(pts[i].beat, rows[i])
    assert b.at(pts[6].beat) == first
    for _ in pts[6:]:
        a.pop()
    assert a.at(pts[6].beat) == first
    # A distant second event can have a nonzero acoustic similarity. With
    # only one past answer the two reads are identical, so no action changes.
    open_pair = [pts[0], pts[8], pts[9]]
    sparse = observations(open_pair, song.clock, parallel_sweeps=True)
    one = reprise.prefix(data, song, open_pair[:1], sparse[:1])
    result = reprise.RepriseMemory(song.clock, one).at(open_pair[1].beat)
    target = reprise.table(data, song, open_pair, sparse, 0, 3)[1]
    np.testing.assert_allclose(result, target, atol=5.e-4)
    assert not any(result[:-1])
    # An excluded phrase cannot seed an analogy; do not corrupt the cache
    # for the unrestricted version, or for another chart of the recording.
    song.quality = dict(unmarked_weight=0, regions=[])
    assert not reprise.table(data, song, pts, rows, 0, n).any()
    song.quality = dict(regions=[dict(start_sec=0., end_sec=11., label='problem', reason='layout')])
    assert not reprise.table(data, song, pts, rows, 0, n).any()
    song.quality = {}
    clone = SimpleNamespace(**vars(song))
    clone.chart_sha256 = 'second'
    same = np.tile(rows[0], (n, 1))
    assert not reprise.table(data, clone, pts, same, 0, n)[:, :-1].any()
    assert len(list(path.rglob('*.npz'))) == 4
    del data._reprise_tables
    np.testing.assert_array_equal(reprise.table(data, song, pts, rows, 0, n), full)


def check_rolling():
    rng = np.random.default_rng(42)
    n = reprise.LIMIT + 33
    beats = np.cumsum(rng.uniform(.125, .333, n))
    x = rng.normal(size=(n, 24)).astype('f')
    rows = rng.integers(0, 2, size=(n, PARALLEL_WIDTH), dtype='i')
    rows[:, I['valid']] = 1
    full = reprise._read(beats*.4, beats, reprise._unit(x), rows)
    k = n - 1 - reprise.LIMIT - reprise.LEAD
    tail = reprise._read(beats[k:]*.4, beats[k:], reprise._unit(x[k:]), rows[k:], n-1-k)
    np.testing.assert_allclose(tail[0], full[-1], atol=2.e-5)
    assert not reprise._read(beats*.4, beats, np.ones_like(x)*.125, rows)[:, :-1].any()
    assert not reprise._read(beats*.4, beats, reprise._unit(x), np.tile(rows[0], (n, 1)))[:, :-1].any()
    w = reprise.Reprise()
    data = torch.from_numpy(full)
    assert not w(data).any()
    w.slopes.data.fill_(1.)
    delta = w(data)
    assert not delta[:, :8].any() and not delta[:, -1].any()
    assert delta.size(1) == WRITER_WIDTH + 1
    assert (delta.abs() <= .8*data[:, -1:].square() + 1.e-6).all()


def check_relative_motion():
    from maichart.levare import relative_motion
    # Exact musical recurrence. The second approach is rotated two keys.
    # Hide the last key entirely, then change it and all future notes.
    opening = [1, 3, 5, 6, 2, 4, 4, 2, 7, 1, 3, 5, 7, 8, 1]
    n = len(opening)
    beats = np.arange(n, dtype=float)
    music = np.eye(n, dtype='f')
    music[-1] = music[4]

    def response(keys, sound=music):
        rows = np.zeros((len(keys), PARALLEL_WIDTH), dtype='f')
        rows[:, [I['tap'], I['valid']]] = 1.
        rows[np.arange(len(keys)), I['pad_1'] + np.array(keys) - 1] = 1.
        return reprise._read(beats*.4, beats, sound, rows, motion=True)[:, reprise.WIDTH:]

    data = response(opening)
    assert data.shape == (n, 8)
    assert np.argmax(data[-1]) == 3 and data[-1, 3] > .03, data[-1]
    # Only the previous contacts and the landing time are allowed.
    np.testing.assert_allclose(response(opening[:-1]+[5]), data, atol=2.e-5)
    for i in (2, 6, 12):
        changed = opening[:i] + [8]*(n-i)
        np.testing.assert_allclose(response(changed)[:i+1], data[:i+1], atol=2.e-5)
    for direction in (-1, 1):
        for offset in range(8):
            pads = (np.arange(8)*direction+offset) % 8
            moved = pads[np.array(opening)-1]+1
            np.testing.assert_allclose(response(moved)[:, pads], data, atol=2.e-5)
    assert not response(opening, np.ones_like(music)*.1).any()
    layer = relative_motion.MotionReprise()
    x = torch.from_numpy(data)
    assert not layer(x).any()
    with torch.no_grad():
        layer.gain.fill_(10.)
        assert layer(x).abs().max() <= .55


def check_audio_cache(path):
    song, _ = sample()
    sound, beat = phrasing.listen(song)
    a, b = phrasing.listen(song, path)
    assert torch.equal(a, sound) and torch.equal(b, beat)
    # A different chart can reuse the timbre but not the first beat or BPM.
    other = SimpleNamespace(audio=song.audio, clock=TempoClock([EventTempo(Fraction(0), 145)], .36))
    a, b = phrasing.listen(other, path)
    assert torch.equal(a[:, :phrasing.SOUND], sound[:, :phrasing.SOUND]) and not torch.equal(b, beat)
    assert torch.equal(a, phrasing.listen(other)[0])
    files = list((path / 'levare' / phrasing.SOUND_POLICY).rglob('*.npz'))
    assert len(files) == 1
    files[0].write_bytes(b'short read')
    assert torch.equal(phrasing.listen(song, path)[0], sound)
    song.audio.identity = dict(audio_sha256='other')
    song.audio.mel[:] = 0
    assert not phrasing.listen(song, path)[0][:, :phrasing.SOUND].any()


def check_performance():
    song, facts = sample()
    x, grid = phrasing.listen(song)
    times = song.clock.at_floats([float(p.beat) for p in song.points])
    y = phrasing.targets(song, facts, times, _quality_curve)
    # Head, start, tail and release are not interchangeable timestamps.
    for k, t in [('hold', .87), ('release', 1.12), ('slide', 1.12),
                 ('trace', 1.62), ('tail', 1.87), ('trace', 2.62 + 1/3), ('tail', 2.62 + 2/3)]:
        assert y[round(t*phrasing.FPS), phrasing.EVENTS.index(k)] > .82, (k,t)
    assert y[round(1.12*phrasing.FPS), 6] == 0
    assert y[50, -4] and not y[50, -2]  # held, not sliding
    assert y[64, -3] and not y[64, -2]  # waiting
    assert y[88, -2] and not y[88, -3]  # tracing
    example = SimpleNamespace(**vars(song))
    example.points = []
    x2, grid2 = phrasing.listen(example)
    torch.testing.assert_close(x, x2)
    torch.testing.assert_close(grid, grid2)
    example.quality = dict(unmarked_weight=0)
    example.points = song.points
    assert not phrasing.targets(example, facts, times, _quality_curve)[:, -1].any()
    # Ignore a rejected Hold's continuation without turning the next good
    # Slide or a simultaneous attack into a negative example.
    example.quality = dict(regions=[dict(start_sec=.78, end_sec=.92, label='problem', reason='layout')])
    partial = phrasing.targets(example, facts, times, _quality_curve)
    assert partial[50, 9] < 0 and partial[50, -1] > 0
    assert partial[56, 8] < 0 and partial[56, 3] > .9
    target = torch.from_numpy(partial)[None]
    plain = torch.zeros_like(target[..., :-1])
    altered = plain.masked_fill(target[..., :-1] < 0, 15.)
    a, b, _ = phrasing.loss_and_mass((plain, altered), target)
    torch.testing.assert_close(a, b)
    read = phrasing.Phrasing(32, 96, 32).eval()
    read.updates.fill_(1)
    vectors = torch.randn(1, 15, 32)
    present = dict(levare_pulse=x[None], levare_pulse_beats=grid[None],
                   levare_music_beats=torch.arange(15)[None].float(),
                   levare_music_mask=torch.ones(1, 15, dtype=torch.bool), condition=torch.tensor([[.9]]))
    plan = read.plan(present, vectors)
    before = torch.tensor([[.5, 2., 4., 17., 85.]])
    body = read.read(plan, before)
    assert body[:, :-1].abs().sum() > 0 and not body[:, -1].any()
    # The length of another song in the batch cannot shift the score.
    for pad in (1, 11, 333):
        longer = dict(present, levare_pulse=torch.nn.functional.pad(x[None], (0, 0, 0, pad)),
                      levare_pulse_beats=torch.nn.functional.pad(grid[None], (0, pad)))
        other = read.plan(longer, vectors)
        torch.testing.assert_close(body, read.read(other, before), atol=1.e-5, rtol=1.e-5)
    with torch.no_grad():
        assert all(not r.any() for r in read.before(plan, before))
        landing = torch.nn.functional.pad(before[..., None], (0, 5))
        assert all(not r.any() for r in read.after(plan, landing, torch.randn(1, 5, 3, 32)))


def check_contract():
    for name in ('levare_reprise', 'levare_phrasing'):
        saved = {name: True}
        assert resolve_music_learning('auto', 'levare_v2', 'resume', saved, 'all', name)
        assert not resolve_music_learning('auto', 'levare_v2', 'finetune', {}, 'all', name)
        for args in [('on', 'levare_v1', 'fresh', {}, 'all'), ('off', 'levare_v2', 'resume', saved, 'all'),
                     ('on', 'levare_v2', 'resume', {}, 'all'), ('on', 'levare_v2', 'finetune', {}, 'music_reading')]:
            try:
                resolve_music_learning(*args, name)
            except ValueError:
                continue
            raise AssertionError(args)


def check_contrast():
    # Same total, opposite musical development. No hard rule rewards simply
    # increasing the number of hits. A hidden transition has no supervision.
    length = 176
    shape = (1, length, phrasing.PERFORMANCE)
    forecast = torch.full(shape, -1.)
    forecast[:, :80, 0] = -4.
    forecast[:, 96:, 0] = .8
    p = forecast.sigmoid()
    truth = torch.cat((p[..., :1], p[..., 1:6]*p[..., :1], p[..., 6:], torch.ones(1, length, 1)), -1)
    correct = phrasing.development_loss(forecast, truth)
    reverse = phrasing.development_loss(forecast.flip(1), truth)
    flat = phrasing.development_loss(forecast.mean(1, keepdim=True).expand_as(forecast), truth)
    assert correct < 1.e-8 and correct < flat < reverse
    ignored = truth.clone()
    ignored[:, 88, -1] = 0
    assert not phrasing.development_loss(forecast.flip(1), ignored)
    padded = lambda x: torch.nn.functional.pad(x, (0, 0, 0, 310))
    torch.testing.assert_close(phrasing.development_loss(padded(forecast.flip(1)), padded(truth)), reverse)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(2113)
    with TemporaryDirectory() as folder:
        check_history(Path(folder))
        check_audio_cache(Path(folder))
    check_rolling()
    check_relative_motion()
    check_performance()
    check_contrast()
    check_contract()
    print('PASS: musical context, revisions, source masks, acoustic clocks and checkpoint policy')
