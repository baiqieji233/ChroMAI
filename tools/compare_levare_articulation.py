"""Describe a pair of complete Simai charts on the same recording clock.

This is a diagnostic, not a ranking function. In particular a reprise, a
long gap and a different response to the same music can all be deliberate.
Only the read-only strict-inner check calls the physical detector.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from maichart.composer_v2.chart_dialect import normalize_training_chart
from maichart.composer_v2.codec import explicit_note_atoms
from maichart.composer_v2.generate import _new_guard
from maichart.composer_v2.hand_timeline import describe
from maichart.event_timing import parse_event_chart
from maichart.levare.group_data import INDEX, observations
from maichart.levare.pressure import chart_pressure
from maichart.tempo_clock import TempoClock


def union(spans):
    """Union in seconds. Two simultaneous slides occupy time only once."""
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1] + 1.e-8:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def coverage(spans, lo, hi):
    lo, hi = np.asarray(lo), np.asarray(hi)
    if not spans:
        return np.zeros_like(hi, dtype=float)
    start, end = np.asarray(spans).T
    cumulative = np.r_[0., np.cumsum(end-start)]

    def at(t):
        ix = np.searchsorted(end, t, side='right')
        return cumulative[ix] + np.where(ix == len(end), 0., (t-start[ix.clip(max=len(end)-1)]).clip(min=0.))

    return (at(hi)-at(lo))/(hi-lo)


def gesture_lengths(spans, lo, hi):
    """Count physical starts before merging coverage, including Touch Hold.

    Report the whole duration of a gesture begun here, even if it ends
    outside this excerpt. A carry from before the cut has no new attack.
    """
    durations = [b-a for a, b in spans if lo-1.e-7 <= a < hi-1.e-7 and b > a]
    carried = sum(1 for a, b in spans if a < lo-1.e-7 and b > lo+1.e-7)
    return dict(starts=len(durations), continuing=carried,
                median_ms=round(float(np.median(durations))*1000, 2) if durations else None,
                longest_ms=round(float(max(durations))*1000, 2) if durations else None)


def repeated(points, length):
    """Share of starts with an exact earlier, disjoint spelling and beat gaps."""
    seen = {}
    matches = possible = 0
    rows = [tuple(sorted(explicit_note_atoms(p.note_text))) for p in points]
    for i in range(len(points)-length+1):
        key = (tuple(rows[i:i+length]), tuple(p.beat - points[i].beat for p in points[i+1:i+length]))
        before = seen.setdefault(key, i)
        if i >= length:
            possible += 1
            matches += i - before >= length
    return dict(matches=int(matches), eligible=possible, share=matches / possible if possible else None)


class Timeline:
    def __init__(self, chart):
        self.doc, self.normalization = normalize_training_chart(chart)
        self.points = self.doc.points
        self.clock = TempoClock(self.doc.tempo_changes, self.doc.audio_first)
        self.t = self.clock.at_floats([float(p.beat) for p in self.points])
        self.facts = observations(self.points, self.clock)
        hold, wait, slide = [], [], []
        for p, t in zip(self.points, self.t):
            for pad, delay, total in describe(p.note_text, self.clock.bpm(p.beat))[1]:
                if pad:
                    hold.append((t, t+total))
                else:
                    wait.append((t, t+delay))
                    slide.append((t+delay, t+total))
        self.gestures = dict(hold=hold, slide=slide)
        self.spans = dict(hold=union(hold), wait=union(wait), slide=union(slide), active=union(hold + slide))
        self.repeated = {str(n): repeated(self.points, n) for n in (8, 16)}

    def regions(self, start, end):
        # Chart time remains unrounded. Only resolve floating-point noise at
        # the two ends of a half-open user-selected interval.
        l, r = np.searchsorted(self.t, (start-1.e-7, end-1.e-7))
        facts = self.facts[l:r]
        count = {name: int(np.count_nonzero(facts[:, INDEX[name]]))
                 for name in ('tap', 'hold', 'slide', 'touch', 'touch_hold', 'chord', 'break_head')}
        # A touch hold and a button hold may begin in the same group.
        count['any_hold'] = int(np.count_nonzero(np.maximum(facts[:, INDEX['hold']],
                                                          facts[:, INDEX['touch_hold']])))
        held = {name: round(float(coverage(spans, start, end)), 5)
                for name, spans in self.spans.items()}
        return dict(start=float(start), end=float(end), groups=int(r-l), group_types=count,
                    fraction_of_time=held, gestures={name: gesture_lengths(spans, start, end)
                                                    for name, spans in self.gestures.items()})

    def summary(self, duration, strict=False):
        state = self.regions(0., duration)
        state.update(normalization=self.normalization, repeated=self.repeated,
                     out_of_audio=len(self.points)-state['groups'],
                     first_sec=float(self.t[0]) if len(self.t) else None,
                     last_sec=float(self.t[-1]) if len(self.t) else None)
        if strict:
            guard = _new_guard(self.doc.tempo_changes, self.doc.audio_first, duration)
            guard.configure_strict_inner('report')
            report = guard.strict_inner_report(self.points)
            state['strict_inner'] = {k: v for k, v in report.items() if k != 'findings'}
        return state

    def curves(self, t, duration, span):
        """Moving averages, only for measurement. No decoder or training cuts."""
        lo, hi = (t - .5*span).clip(min=0.), (t + .5*span).clip(max=duration)
        left, right = np.searchsorted(self.t, (lo, hi))
        activity = coverage(self.spans['active'], lo, hi)
        roles = {}
        for name in ('hold', 'slide', 'touch', 'chord', 'break_head', 'any_hold'):
            column = self.facts[:, INDEX['hold' if name == 'any_hold' else name]]
            if name == 'any_hold':
                column = np.maximum(column, self.facts[:, INDEX['touch_hold']])
            counts = np.r_[0., np.cumsum(column > 0, dtype=np.float64)]
            roles[name] = (counts[right]-counts[left])/(hi-lo)
        return dict(heads=(right-left)/(hi-lo), activity=activity,
                    pressure=chart_pressure(self.points, self.clock, t)[0], **roles)


def correlation(lhs, rhs):
    if min(np.std(lhs), np.std(rhs)) < 1.e-6:
        return None
    return round(float(np.corrcoef(lhs, rhs)[0, 1]), 5)


def compare(left, right, duration):
    """Keep the reference, the comparison and independent null shifts visible."""
    t = np.arange(.05, duration, .1)
    out = {}
    for span in (1.5, 5.):
        a, b = [x.curves(t, duration, span) for x in (left, right)]
        for name, values in a.items():
            if span != 1.5 and name == 'pressure':
                continue  # Chart;Gate uses its own adaptive width.
            here = correlation(values, b[name])
            misaligned = [correlation(values, np.roll(b[name], int(s*len(t)))) for s in (.17,.33,.52,.71,.85)]
            out[name if name == 'pressure' else f'{name}_{span:g}s'] = dict(
                aligned=here, shifted_median=float(np.median(misaligned)) if here is not None else None,
                mean_left=round(float(values.mean()), 4), mean_right=round(float(b[name].mean()), 4))
    return out


def main():
    parser = argparse.ArgumentParser(description='比较同一录音下两张谱的落音、长动作和局部变化。')
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--left-slot', type=int, default=5)
    parser.add_argument('--right-slot', type=int, default=5)
    parser.add_argument('--seconds', type=float, help='音频总时长（秒），提供 --audio 后可省略')
    parser.add_argument('--audio', type=Path, help='从现有 MERT 缓存按录音查找复现乐句与对照，不提取新特征')
    parser.add_argument('--cache-dir', type=Path, default=Path('cache/chart_composer_v2'))
    parser.add_argument('--mert-model', type=Path, help='仅在使用本地 MERT 目录建立缓存时填写')
    parser.add_argument('--range', action='append', type=float, nargs=2, metavar=('START', 'END'), default=[])
    parser.add_argument('--strict-inner', action='store_true')
    args = parser.parse_args()
    audio = None
    if args.audio is not None:
        from maichart.composer_v2.audio import AudioFeatureStore
        try:
            store = AudioFeatureStore(args.cache_dir, 'mert', args.mert_model, device='cpu')
            audio = store.load(args.audio)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f'未能读取该录音对应的 MERT 缓存，可去掉 --audio 只比较谱面。{exc}')
        if args.seconds is not None and abs(args.seconds-audio.duration_sec) > .5:
            parser.error('录音缓存与手动填写的时长相差超过半秒，请检查是否选了同一版录音。')
        args.seconds = float(audio.duration_sec)
    if args.seconds is None or not np.isfinite(args.seconds) or args.seconds < .1 or any(
            not 0 <= start < end <= args.seconds for start, end in args.range):
        parser.error('请使用有效的录音时长，检查范围须在录音内。')
    charts = [Timeline(parse_event_chart(path, slot)) for path, slot in
              ((args.left, args.left_slot), (args.right, args.right_slot))]
    output = {key: dict(summary=x.summary(args.seconds, args.strict_inner),
                        regions=[x.regions(a, b) for a, b in args.range])
              for key, x in zip(('left', 'right'), charts)}
    output['comparison'] = compare(*charts, args.seconds)
    if audio is not None:
        from levare_recurrence import paired
        output['recurring_music'] = paired(audio, *charts)
    print(json.dumps(output, indent=2, allow_nan=False, ensure_ascii=False))


if __name__ == '__main__':
    main()
