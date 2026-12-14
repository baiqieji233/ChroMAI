"""Optional resampling when an actual timing proposal skips active music."""
from bisect import bisect_right
from fractions import Fraction

import numpy as np


class MusicGapRecovery:
    def __init__(self, song, *, end_only=False):
        self.clock = song.clock
        self.duration = song.audio.duration_sec
        self.end_only = end_only
        self.corrections = []
        self.curve = None
        # Half-second bins must contain both audible energy and changes in the
        # spectrum. A held tone, a fade to silence or isolated clicks can rest.
        mel = song.audio.mel
        times = song.audio.mel_times_sec
        flux, energy = mel[:, -2], mel[:, -1]
        energy_floor = max(.05, float(np.quantile(energy, .75)) - 2.)
        flux_floor = max(.015, float(np.quantile(flux, .75)) * .45)
        edges = np.arange(0., self.duration + .5, .5)
        indices = np.searchsorted(times, edges)
        def active_runs(min_energy, min_flux):
            # Prefix sums keep the second (quiet foreground) pass cheap.
            enough_energy = np.diff(np.r_[0, np.cumsum(energy >= min_energy)][indices])
            enough_flux = np.diff(np.r_[0, np.cumsum(flux >= min_flux)][indices])
            width = np.diff(indices)
            active = (width > 0) & (enough_energy >= .65 * width) & (enough_flux >= .25 * width)
            changes = np.flatnonzero(np.diff(np.r_[False, active, False]))
            return [[edges[i], edges[j]] for i, j in changes.reshape(-1, 2) if edges[j] - edges[i] >= 2.25]

        self.runs = active_runs(energy_floor, flux_floor)
        self.foreground = active_runs(.05, .015) if end_only else ()
        self.ends = [end for _, end in self.runs]

    def set_curve(self, profile):
        points = profile['points']
        times = np.asarray([0., *(p['time_sec'] for p in points), self.duration])
        rates = np.asarray([points[0]['event_rate'], *(p['event_rate'] for p in points), points[-1]['event_rate']])
        integral = np.r_[0., np.cumsum(np.diff(times)*(rates[1:]+rates[:-1])*.5)]
        self.curve = times, rates, integral

    def _expected_onsets(self, second):
        times, rates, integral = self.curve
        i = min(len(times)-2, bisect_right(times, second)-1)
        rate = np.interp(second, times, rates)
        return integral[i] + (second-times[i])*(rates[i]+rate)*.5

    def _beat(self, second):
        i = max(0, bisect_right(self.clock.seconds, second) - 1)
        return self.clock.beats[i] + Fraction(str((second - self.clock.seconds[i]) * self.clock.bpms[i] / 60.))

    def _resume_from(self, covered, confirmed, span):
        # A loud passage can disprove an early EOS without being the first
        # place worth writing. Allow quieter changing music before it, but
        # never use that weaker evidence on its own to veto an ending.
        for left, right in self.foreground:
            start = max(covered, left)
            while start < confirmed and start + span <= right:
                if self._expected_onsets(start + span) - self._expected_onsets(start) >= 1.:
                    return start
                start += .5
        return confirmed

    def window(self, after, proposed, end, occupied_until, *, numeric_retry=False):
        if self.end_only and ((proposed is not None and not numeric_retry) or self.curve is None):
            return None
        onset = max(0., self.clock.at(after)) if after >= 0 else 0.
        covered = max(onset, occupied_until)
        stop = min(self.duration, self.clock.at(proposed if proposed is not None else end))
        if self.end_only:
            # A local edit boundary is not a proposed end of the song. A
            # failed decimal close may also have turned into a distant beat.
            # Require the same independent evidence *inside* that gap.
            if self.clock.at(end) < self.duration - .01:
                return None
            stop = min(stop, self.duration - 8.)
        span = min(4., max(2.25, 8 * 60. / self.clock.bpm(max(0, after))))
        if stop - covered <= span:
            return None
        for i in range(bisect_right(self.ends, covered), len(self.runs)):
            left, right = self.runs[i]
            start = max(covered, left)
            deadline = start + span
            if self.curve is not None:
                # Audible music can still be an authored rest. Look further
                # into this run if the predicted density picks up again.
                while deadline < stop and deadline <= right and deadline < self.duration - 2.:
                    if self._expected_onsets(deadline) - self._expected_onsets(start) >= 1.:
                        break
                    start += .5
                    deadline = start + span
            if deadline >= stop:
                break
            if deadline <= right and deadline < self.duration - 2.:
                if self.end_only:
                    # One accent, a decaying Hold or an isolated musical
                    # pickup is insufficient. Require independent continued
                    # activity and predicted attacks BEYOND the retry range.
                    more = min(stop, right)
                    if (more < deadline + span or
                            self._expected_onsets(more) - self._expected_onsets(deadline) < 1.):
                        continue
                    start = self._resume_from(covered, start, span)
                # Following a quiet bridge or a long Hold, resample where the
                # music resumes. Apply the same activity and density checks
                # before the first event, where there is no previous onset.
                lower = max(after, self._beat(start) - Fraction(1, 192)) if start > onset + .5 else after
                return lower, min(end, self._beat(deadline))
        return None

    def record(self, after, proposed, bounds, end):
        stop = min(self.duration, self.clock.at(proposed if proposed is not None else end))
        self.corrections.append(dict(after=str(after), proposed=str(proposed) if proposed is not None else 'EOS',
            after_sec=round(max(0., self.clock.at(after)),3) if after >= 0 else 0., proposed_sec=round(stop,3),
            retry_after=str(bounds[0]), retry_before=str(bounds[1]),
            retry_after_sec=round(max(0., self.clock.at(bounds[0])),3) if bounds[0] >= 0 else 0.,
            retry_before_sec=round(self.clock.at(bounds[1]),3)))
