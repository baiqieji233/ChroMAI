"""Optional, offline recurrence test for compare_levare_articulation.

Choose all three positions from cached audio and one tempo map, then read
the same positions on both charts. Do not use this statistic as a reward.
The writer uses acoustic contrasts; this check uses MERT too, which the
backbone can also access. It is a different measurement, not a blind judge.
"""
import math

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from maichart.composer_v2.data import _beats_at_seconds
from maichart.composer_v2.motion_writing import CONTACT, MOVEMENT, PATHS
from maichart.levare.group_data import INDEX


PROBES = (-1.20, -.91, -.63, -.35, -.14, .02, .22, .42, .64, .91, 1.26)
RADIUS = 1.35
TOLERANCE = .030


def windows(audio, clock):
    """A current accent, an earlier recurrence, and a level-matched control.

    The beat is a phase control, not a chart boundary. Windows and tolerances
    belong solely to this retrospective measurement. A song without a usable
    control yields no comparisons, even when it has self-similar music.
    """
    frames = np.asarray(audio.mel_times_sec, dtype=np.float64)
    mel = np.asarray(audio.mel, dtype=np.float32)
    if len(frames) < 3 or not len(audio.semantic):
        return []
    envelope = mel[:, -2:]
    x = (envelope-envelope.mean(0)) / envelope.std(0).clip(min=.01)
    rise = np.diff(mel[:, :96], axis=0, prepend=mel[:1, :96]).clip(min=0.).mean(1)
    peaks, _ = find_peaks(rise, distance=55)
    cue = frames[peaks]
    cue = cue[(cue > 9.) & (cue < audio.duration_sec-1.5)]
    if not len(cue):
        return []
    beats = _beats_at_seconds(clock, cue)
    spacing = np.arange(1, 1 + min(640, math.ceil(max(beats))))
    if not len(spacing):
        return []
    earlier = clock.at_floats(beats[:, None]-spacing[None])
    delay = cue[:, None]-earlier
    keep = (delay > 6.) & (delay < 108.) & (earlier > 1.5)
    tempos = np.asarray(clock.bpms)
    positions = np.asarray(clock._beat_floats)

    def bpm(t):
        at = np.searchsorted(positions, _beats_at_seconds(clock, t.ravel()), side='right')-1
        return tempos[at.clip(min=0)].reshape(t.shape)

    reference = bpm(cue)
    for shift in (-RADIUS, 0., RADIUS):
        keep &= np.abs(bpm(cue+shift)[:, None]/reference[:, None]-1.) < .001
        keep &= np.abs(bpm(earlier+shift)/reference[:, None]-1.) < .001
    rows, cols = np.nonzero(keep)
    if not len(rows):
        return []
    old = earlier[rows, cols]
    frames_mert = np.asarray(audio.semantic, dtype=np.float32)
    if frames_mert.ndim != 2 or frames_mert.shape[1] != 1024:
        raise ValueError('乐句对照需要 MERT 330M 录音缓存')
    bank = frames_mert.reshape(len(frames_mert), 128, -1).mean(2)
    bank = (bank-bank.mean(0)) / bank.std(0).clip(min=.025)
    bank /= np.linalg.norm(bank, axis=-1, keepdims=True).clip(min=1.e-5)

    def vectors(t):
        return bank[np.searchsorted(audio.semantic_times_sec, t).clip(0, len(bank)-1)]

    similarity = np.full(earlier.shape, -2., dtype=np.float32)
    # Bound temporary gathers on unusually long recordings.
    for start in range(0, len(rows), 8192):
        chunk = slice(start, start+8192)
        a, b = rows[chunk], cols[chunk]
        total = sum(np.einsum('ij,ij->i', vectors(cue[a]+h), vectors(old[chunk]+h)) for h in PROBES)
        similarity[a, b] = total / len(PROBES)
    energy = uniform_filter1d(x, size=245, axis=0)
    profiles = energy[np.searchsorted(frames, earlier).clip(0, len(x)-1)]
    candidates = []
    for i, t in enumerate(cue):
        if keep[i].sum() < 6:
            continue
        j = similarity[i].argmax()
        if similarity[i, j] < .35:
            continue
        gap = np.abs(profiles[i]-profiles[i, j])
        distance = np.abs(np.log(delay[i].clip(min=1.)/delay[i, j]))
        ok = (keep[i] & (np.abs(earlier[i]-earlier[i, j]) > 4.)
              & (similarity[i] < similarity[i, j]-.27) & (gap.max(1) < .23))
        if ok.any():
            k = np.where(ok, gap.mean(1) + .075*distance, np.inf).argmin()
            candidates.append((float(t), float(earlier[i, j]), float(earlier[i, k]),
                               float(similarity[i, j]), float(similarity[i, k])))
    chosen = []
    for row in sorted(candidates, key=lambda group: -group[3]):
        if all(abs(row[0]-other[0]) >= 2*RADIUS for other in chosen):
            chosen.append(row)
    return sorted(chosen)


def _nearest(left, right):
    distance = np.abs(left[:, None]-right[None])
    match = distance.argmin(1)
    pairs = (distance.min(1) < TOLERANCE) & (distance.argmin(0)[match] == np.arange(len(left)))
    return np.flatnonzero(pairs), match[pairs]


def response(timeline, triples):
    """Count only mutual, unique matches. Report all denominators separately."""
    t = timeline.t

    def pack(names):
        bits = (timeline.facts[:, [INDEX[k] for k in names]] > 0).astype(np.int64)
        return bits @ (1 << np.arange(len(names)))

    tag = pack(CONTACT)
    positions = pack(['pad_' + str(i+1) for i in range(8)])
    spell = np.asarray([p.note_text for p in timeline.points])
    motion = pack(MOVEMENT)
    path = pack(['slide_' + k for k in PATHS])
    tests = {'role': tag, 'role_and_pads': positions + 256*tag, 'spelling': spell,
             'movement': motion, 'slide_family': path}
    counts = {name: [0, 0, 0] for name in tests}
    f1 = []
    for a, b, c, *_ in triples:
        u, v, w = (np.flatnonzero((t >= x-RADIUS) & (t < x+RADIUS)) for x in (a, b, c))
        if not len(u) or not len(v) or not len(w):
            continue
        i, p = _nearest(t[u]-a, t[v]-b)
        j, q = _nearest(t[u]-a, t[w]-c)
        common, l, r = np.intersect1d(i, j, return_indices=True)
        now, close, control = u[common], v[p[l]], w[q[r]]
        f1.append((2*len(i)/(len(u)+len(v)), 2*len(j)/(len(u)+len(w))))
        for key, code in tests.items():
            mask = code[now] != 0 if key in ('movement', 'slide_family') else np.ones(len(now), bool)
            counts[key][0] += int(mask.sum())
            counts[key][1] += int(((code[now] == code[close]) & mask).sum())
            counts[key][2] += int(((code[now] == code[control]) & mask).sum())

    def metric(n, x, y):
        return dict(count=n, similar=x/n if n else None, control=y/n if n else None)

    return dict(aligned_windows=len(f1), onset_f1=metric(len(f1), *np.sum(np.asarray(f1).reshape(-1, 2), axis=0)),
                **{name: metric(*totals) for name, totals in counts.items()})


def paired(audio, left, right):
    triples = windows(audio, left.clock)
    return dict(anchors_sec=[dict(now=a, similar=b, control=c, similarity=sim, control_similarity=other)
                             for a, b, c, sim, other in triples],
                matching_clock='left', tolerance_ms=TOLERANCE*1000, radius_sec=RADIUS,
                left=response(left, triples), right=response(right, triples))
