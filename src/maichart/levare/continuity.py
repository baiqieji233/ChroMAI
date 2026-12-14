"""Measure departures from an established pattern, without another model pass.

The marks belong to the scoring code only. The chart is allowed to determine
which answers count, never which answers are offered to the writer.
"""
import numpy as np
import torch


FIELDS = ('clock', 'clock_kept', 'clock_changed', 'shifted_grid', 'other_grid',
          'kind', 'kind_kept', 'kind_changed', 'clock_and_kind')
MAX_PERIOD = 8


def previous_kind(times, kinds, chords, trusted):
    """Propose a continuation from the past at this known onset.

    Require two occurrences and at least four prior groups. The shortest
    matching period wins. Include the gap to the known onset, never its
    actual first note or chord. This is a diagnostic, not a phrasing rule.
    """
    n = len(times)
    result = np.full(n, -1, np.int64)
    if n < 5:
        return result
    gap = np.diff(times, prepend=times[0])
    form = 2*kinds + chords
    rejected = np.r_[0, np.cumsum(~trusted)]
    for period in range(1, min(MAX_PERIOD, (n-1)//2)+1):
        need = max(4, 2*period)
        i = np.arange(need, n)
        # No judgement through an excluded or unobserved stretch.
        eligible = (rejected[i] == rejected[i-need]) & (result[i] < 0)
        eligible &= (gap[i] < .68) & (np.abs(gap[i]-gap[i-period]) < .025)
        for lag in range(1, need-period+1):
            j = i - lag
            eligible &= (form[j] == form[j-period]) & (gap[j] < .68)
            if lag < need-period:
                eligible &= np.abs(gap[j]-gap[j-period]) < .025
        rows = i[eligible]
        result[rows] = kinds[rows-period]
    return result


def markers(song, facts, codec, begin, end, quality):
    """Keep the context across loader cuts. One tiny row per scored event."""
    from .group_data import PARALLEL_INDEX as FIELD

    start = max(0, begin - 2*MAX_PERIOD)
    points = song.points[start:end]
    n = len(points)
    rows = np.zeros((n, 3), np.int64)
    if n:
        beats = [p.beat for p in points]
        times = song.clock.at_floats([float(b) for b in beats])
        valid = facts[start:end, FIELD['valid']] > 0
        approved = (quality(song, times) > 0) & valid
        first = np.fromiter((codec._encode_note_text(p.note_text)[0] for p in points), np.int64)
        chords = facts[start:end, FIELD['chord']] > 0
        rows[:, 0] = previous_kind(times, first, chords, approved)
        # Separate an uncommon absolute phase followed by ordinary steps
        # from a genuinely unusual inter-onset interval. Use exact fractions.
        steps = [b-a for a, b in zip(beats, beats[1:])]
        rows[1:, 1] = [1 if 48 % b.denominator == 0 else
                       2 if 48 % step.denominator == 0 else 3
                       for b, step in zip(beats[1:], steps)]
        # Same three prior spacings. A new spacing can be faster or slower.
        for i in range(4, n):
            if steps[i-4] == steps[i-3] == steps[i-2] and approved[i-4:i].all():
                rows[i, 2] = 1 if steps[i-1] == steps[i-2] else 2
    return torch.from_numpy(rows[begin-start:])


def locate(batch, marks, codec, device):
    """Bind scored labels to their projected positions, on the CPU only."""
    labels = batch['labels'].numpy()
    valid = (labels >= 0) & (batch['token_weights'].numpy() > 0)
    if 'sample_weight' in batch:
        valid &= batch['sample_weight'].numpy().reshape(-1, 1) > 0
    row, left = np.nonzero(labels == codec.at_id)
    other, delim = np.nonzero(labels == codec.phase_id)
    if not len(row):
        return None
    if not np.array_equal(row, other) or np.any(delim <= left) or np.any(delim+2 >= labels.shape[1]):
        raise ValueError('验证时完整拍位和首个音符未对齐')
    group = np.arange(len(row)) - np.searchsorted(row, row)
    expected, grid, change = marks.numpy()[row, group].T
    right = delim + 1
    invalid = np.cumsum(~valid, axis=1)
    timed = invalid[row, right] == invalid[row, left]
    layout = valid[row, right+1]
    # The start marker is already selected. Score every integer character,
    # the delimiter and the exact phase. The first kind is conditional on
    # knowing that beat, even if its own time prediction was wrong.
    a = left + row*labels.shape[1]
    b = right + row*labels.shape[1]
    truth = labels[row, right+1]
    if 'loss_positions' in batch:
        selected = batch['loss_positions'].numpy()
        a, b = np.searchsorted(selected, a), np.searchsorted(selected, b)
    coords = np.stack((a, b, truth, expected, timed, layout, grid, change))
    kinds = [i for i, name in enumerate(codec.tokens) if name.startswith('N:')]
    return (torch.as_tensor(coords, dtype=torch.long, device=device),
            torch.as_tensor(kinds, dtype=torch.long, device=device))


def totals(batch, logits, locations):
    indices, kinds = locations
    left, right, truth, expected, timed, layout, grid, change = indices
    labels = batch['labels'].reshape(-1)
    if 'loss_positions' in batch:
        labels = labels.index_select(0, batch['loss_positions'])
    scores = logits.reshape(-1, logits.size(-1))
    misses = scores.argmax(-1).ne(labels).cumsum(0)
    exact = misses[right] == misses[left]
    choice = kinds[scores[(right+1)[:, None], kinds].argmax(-1)]
    correct = choice.eq(truth)
    timing = timed.bool() & grid.ne(0)
    kind = layout.bool()
    certain = kind & expected.ge(0)
    departed = certain & expected.ne(truth)
    conditions = torch.stack((timing, timing & change.eq(1), timing & change.eq(2),
                              timing & grid.eq(2), timing & grid.eq(3), kind,
                              certain & ~departed, departed, kind & timing))
    answers = torch.stack((exact,)*5 + (correct,)*3 + (exact & correct,))
    return torch.stack((conditions.sum(-1), (answers & conditions).sum(-1)))


def summary(counts):
    return {field: dict(count=n, hits=k) for field, (n, k)
            in zip(FIELDS, counts.T.tolist(), strict=True)}
