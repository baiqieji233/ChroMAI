"""Adaptive recording landmarks for pressure and anticipation.

Duration scales describe acoustic evidence, not chart or generation boundaries.
All features here must be reproducible given only the audio and tempo map.
"""
from heapq import heappop, heappush

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from maichart.composer_v2.data import _beats_at_seconds


VERSION = 'levare_acoustic_coverage_v2'
CUES = 10


def _coverage(scores, budget):
    """Refine the best remaining gap; don't spend the whole budget on a loud chorus."""
    n = len(scores)
    if n <= budget:
        return np.arange(n, dtype=np.int64)
    pending = []
    selected = [0, n - 1]

    def enqueue(left, right):
        if right <= left + 1:
            return
        distance = np.arange(1, right - left)
        values = scores[left+1:right] * np.minimum(distance, right-left-distance) ** .8
        best = values.argmax()
        heappush(pending, (-values[best], int(left + 1 + best), left, right))

    enqueue(0, n - 1)
    while len(selected) < budget:
        _, mid, left, right = heappop(pending)
        selected.append(mid)
        enqueue(left, mid)
        enqueue(mid, right)
    return np.array(sorted(selected), dtype=np.int64)


def locate(times, mel, limit):
    """Spend full attention on at most limit frames. Keep cheaper extra peaks in between."""
    n = len(times)
    step = max(.001, (times[-1] - times[0]) / max(n - 1, 1))
    bands = mel[:, :96].reshape(n, 12, 8).mean(-1, dtype=np.float64)
    flux = np.log1p(mel[:, 96].clip(min=0).astype(np.float64))
    shifts = np.abs(np.diff(bands, axis=0, prepend=bands[:1])).mean(1)
    features = np.column_stack((bands, flux, flux ** 2, shifts))
    z = (features - features.mean(0)) / features.std(0).clip(min=1.e-5)
    integral = np.vstack((np.zeros(z.shape[1]), z.cumsum(0)))
    change = np.zeros(n)
    contrasts = []
    sustained = []
    for scale in (.15, .45, 1.35, 4.):
        w = max(1, round(scale / step))
        if 2*w >= n:
            contrasts.append(np.zeros(n))
            continue
        slope = (integral[2*w:] - 2*integral[w:-w] + integral[:-2*w]) / w
        difference = np.sqrt(np.square(slope[:, :12]).mean(1)) + .5*np.abs(slope[:, 12:]).mean(1)
        novelty = np.zeros(n)
        novelty[w:n-w+1] = difference
        novelty /= max(np.quantile(novelty, .90), 1.e-6)
        change = np.maximum(change, novelty)
        contrasts.append(np.pad(slope[:, 12], (w, w-1)))
        if scale >= 1.35:
            sustained.append(novelty)
    onset = flux / max(np.quantile(flux, .95), .001)
    combined = change + .55 * onset

    def mean(values, duration):
        return uniform_filter1d(values, min(n, max(1, round(duration/step))), mode='reflect')

    prominent = np.maximum(0., combined / (mean(combined, 2.45) + .001) - 1.)
    relative = change / (mean(change, 2.45) + .001)
    scores = np.clip(.6 * prominent + .65 * onset + .7 * relative, .05, 3.)
    selected = _coverage(scores, limit)
    # Adjacent broad changes can cancel in a single comparison of the
    # complete song's two halves. Find local peaks of sustained contrast on
    # the FULL recording. Keep at least two representatives per profile.
    boundaries = np.zeros(len(selected), dtype=np.int64)
    if sustained:
        score = mean(np.mean(sustained, axis=0), .30)
        peaks, properties = find_peaks(score, prominence=.34, height=.55)
        for peak in peaks[np.argsort(-properties['prominences'])]:
            right = np.searchsorted(selected, peak)
            i = right - int(selected[right] - peak > peak - selected[right-1])
            if 2 <= i <= len(selected)-2 and not boundaries[i-1:i+2].any():
                selected[i] = peak
                boundaries[i] = 1
    sections = boundaries.cumsum()
    # Pick cheap, high-resolution attacks inside the gaps. Favour uncovered
    # regions over multiple frames from the same onset. No additional MERT
    # reads or quadratic attention, and no fabricated transients in silence.
    attacks = find_peaks(onset)[0]
    right = np.searchsorted(selected, attacks)
    distance = np.minimum(selected[right]-attacks, attacks-selected[right-1])
    importance = onset[attacks] * np.sqrt(distance)
    best = np.zeros(len(selected))
    np.maximum.at(best, right, importance)
    choices = np.flatnonzero((importance > 0.) & (importance == best[right]))
    _, keep = np.unique(right[choices], return_index=True)
    extra = attacks[choices[keep]]
    dense = np.sort(np.concatenate((selected, extra)))
    cues = np.column_stack((onset[dense], change[dense], relative[dense],
                            mean(onset, .3)[dense], mean(onset, 1.5)[dense],
                            z[dense, :12].mean(1), *(v[dense] for v in contrasts)))
    return dict(indices=selected, sections=sections, detail=dense,
                cues=cues.clip(-6., 6.).astype(np.float32))


def valid_details(data):
    indices, detail = data['indices'], data['detail']
    ids = data['sections']
    return (ids.shape == indices.shape and ids.dtype.kind in 'iu' and ids[0] == 0
            and np.isin(np.diff(ids), (0, 1)).all()
            and detail.ndim == 1 and detail.dtype.kind in 'iu'
            and len(indices) <= len(detail) < 2*len(indices)
            and detail[0] == indices[0] and detail[-1] == indices[-1]
            and np.all(np.diff(detail) > 0) and np.isin(indices, detail).all()
            and data['cues'].shape == (len(detail), CUES) and data['cues'].dtype == np.float32
            and np.isfinite(data['cues']).all())


def inputs(data, stamps, clock):
    indices = data['indices']
    detail = data['detail']
    seconds = stamps[detail]
    owner = np.searchsorted(indices, detail, side='right') - 1
    return dict(levare_prep_seconds=torch.as_tensor(seconds, dtype=torch.float32),
                levare_prep_beats=torch.as_tensor(_beats_at_seconds(clock, seconds), dtype=torch.float32),
                levare_prep_owner=torch.as_tensor(owner, dtype=torch.long),
                levare_prep_cues=torch.from_numpy(data['cues']),
                levare_prep_valid=torch.ones(len(detail), dtype=torch.bool))
