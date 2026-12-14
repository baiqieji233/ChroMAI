"""Listen for the moments a player could articulate, including the silent ones.

Dense acoustic time is independent of the Simai clock and of decoder windows.
Only the loss sees the author's contacts. An attack, starting a slide, reaching
its tail and releasing a hold are different, possibly simultaneous actions.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from maichart.composer_v2.data import _beats_at_seconds
from maichart.composer_v2.hand_timeline import describe
from .cache import read_or_build
from .group_data import PARALLEL_INDEX as FIELD


POLICY = 'levare_phrasing_spans_v1'
TARGET_SCHEMA = POLICY + '_masked_carry'
SOUND_POLICY = 'levare_phrasing_audio_v1'
FPS = 50
HOP = 4
SOUND = 26
RHYTHM = 10
IMPULSES = ('attack', 'chord', 'hold', 'slide', 'touch', 'break', 'trace', 'tail', 'release')
STATES = ('holding', 'waiting', 'tracing')
EVENTS = (*IMPULSES, *STATES)
PERFORMANCE = len(EVENTS)
CUES = PERFORMANCE * 5
ARRIVAL = CUES + PERFORMANCE + len(STATES)


def _bands(audio, seconds):
    """Compress existing 100 Hz Mel/flux frames. Include *unselected* sounds."""
    frames = np.asarray(audio.mel, np.float32)
    if len(frames):
        bands = frames[:, :96].reshape(-1, 8, 12)
        delta = np.diff(bands, axis=0, prepend=bands[:1])
        features = np.column_stack((bands.mean(-1), delta.clip(min=0).mean(-1),
                                    (-delta).clip(min=0).mean(-1), frames[:, 96:]))
        at = np.searchsorted(audio.mel_times_sec, seconds - 1.e-6).clip(max=len(frames)-1)
        sound = (features[at] + features[(at+1).clip(max=len(frames)-1)]) * .5
        sound = (sound - sound.mean(0, dtype=np.float64)) / sound.std(0, dtype=np.float64).clip(min=.01)
        return sound.clip(-5., 5.).astype(np.float16)
    return np.zeros((len(seconds), SOUND), dtype=np.float16)


def listen(song, cache_dir=None):
    """Cache only the recording, never a particular chart's grid or labels."""
    audio, clock = song.audio, song.clock
    n = max(1, int(np.ceil(float(audio.duration_sec)*FPS)))
    seconds = np.arange(n, dtype=np.float64) / FPS
    identity = getattr(audio, 'identity', None) or {}

    def valid(data):
        x = data['bands']
        return x.dtype == np.float16 and x.shape == (n, SOUND) and np.isfinite(x).all()

    # Shuffled slices revisit a recording many times after it has left RAM.
    # Keep 26 fp16 values per frame. The more expensive MERT bank is untouched.
    key = (identity, n) if identity.get('audio_sha256') else None
    sound = read_or_build(cache_dir, SOUND_POLICY, key, lambda: dict(bands=_bands(audio, seconds)),
                          valid, single_writer=True)['bands']
    beats = _beats_at_seconds(clock, seconds)
    phase = (beats % 1)[:, None] * (2*np.pi*np.arange(1, 5))
    positions = np.searchsorted(clock._beat_floats, beats, side='right').clip(min=1)-1
    bpm = np.asarray(clock.bpms)[positions]
    # The last channel is validity. Do not expose total note count, the
    # chart's first/last note, time to its next sound or its subdivisions.
    view = np.empty((n, SOUND + RHYTHM), dtype=np.float16)
    view[:, :SOUND] = sound
    view[:, SOUND:SOUND+4] = np.sin(phase)
    view[:, SOUND+4:SOUND+8] = np.cos(phase)
    view[:, -2] = np.log(bpm / 150.)
    view[:, -1] = 1.
    return torch.from_numpy(view), torch.from_numpy(beats.astype(np.float32))


def targets(song, facts, times, quality):
    """Spread exact times gently across nearby frames, keeping overlapping roles."""
    n = max(1, int(np.ceil(float(song.audio.duration_sec)*FPS)))
    seconds = np.arange(n, dtype=np.float64) / FPS
    visible = quality(song, times) > 0
    valid = facts[:, FIELD['valid']] > 0
    supervised = quality(song, seconds).astype(np.float32)
    if song.learning_role != 'full':
        supervised.fill(0.)
    y = np.zeros((n, PERFORMANCE), np.float32)
    end = float(song.audio.duration_sec)

    def add(column, stamps):
        stamps = np.asarray(stamps, np.float64)
        stamps = stamps[(stamps >= 0.) & (stamps <= end)]
        ix = np.rint(stamps*FPS).astype(np.int64)[:, None] + np.arange(-3, 4)
        weights = np.exp(-.5 * ((ix / FPS - stamps[:, None]) / .018)**2)
        inside = (ix >= 0) & (ix < n)
        if column is None:
            supervised[ix[inside]] = 0.
        else:
            np.maximum.at(y[:, column], ix[inside], weights[inside])

    active = valid & visible
    add(None, times[~active])
    add(0, times[active])
    holds = (facts[:, FIELD['hold']] + facts[:, FIELD['touch_hold']]) > 0
    slides = facts[:, FIELD['slide']] > 0
    for k, ok in enumerate((facts[:, FIELD['chord']], holds, slides, facts[:, FIELD['touch']],
                            facts[:, FIELD['break_head']]), 1):
        add(k, times[active & (ok > 0)])
    trace, tail, release = [], [], []
    # These are observable intervals, not hand assignments. Superimposed
    # stars can be followed in several ways. A wait is not a moving hand.
    def occupy(channel, begin, stop):
        first, last = np.searchsorted(seconds, (begin - 1.e-8, stop - 1.e-8))
        y[first:last, channel] = 1.

    for i in np.flatnonzero(active & (slides | holds)):
        point = song.points[i]
        for pad, wait, total in describe(point.note_text, song.clock.bpm(point.beat))[1]:
            if pad:
                release.append(times[i] + total)
                occupy(-3, times[i], times[i]+total)
            else:
                trace.append(times[i] + wait)
                tail.append(times[i] + total)
                occupy(-2, times[i], times[i]+wait)
                occupy(-1, times[i]+wait, times[i]+total)
    for k, stamps in enumerate((trace, tail, release), 6):
        add(k, stamps)
    # A long gesture that started in a rejected region is *unknown* when
    # positive supervision resumes. Its missing tail must not teach the
    # model that both hands are idle. Preserve unrelated attacks and taps.
    for i in np.flatnonzero(~active & (slides | holds)):
        point = song.points[i]
        for pad, wait, total in describe(point.note_text, song.clock.bpm(point.beat))[1]:
            lo, hi = np.searchsorted(seconds, (times[i] - .07, times[i] + total + .07))
            columns = (8, 9) if pad else (6, 7, 10, 11)
            region = y[lo:hi, columns]
            y[lo:hi, columns] = np.where(region > 0., region, -1.)
    return np.column_stack((y, supervised)).astype(np.float16)


def teacher(dataset, song, facts, times, quality):
    identity = None
    if song.chart_sha256 and song.audio.identity.get('audio_sha256'):
        identity = (song.chart_sha256, song.difficulty, song.audio.identity, dataset.group_schema,
                    tuple(song.clock.beats), tuple(song.clock.bpms), float(song.clock.seconds[0]),
                    song.quality, song.learning_role, song.audio.duration_sec)
    size = max(1, int(np.ceil(song.audio.duration_sec * FPS)))

    def valid(data):
        x = data['labels']
        return (x.dtype == np.float16 and x.shape == (size, PERFORMANCE + 1)
                and np.isfinite(x).all() and x[:, :6].min() >= 0 and x[:, -1].min() >= 0
                and x[:, 6:-1].min() >= -1 and x[:, :-1].max() <= 1)

    data = read_or_build(dataset.cache_dir, TARGET_SCHEMA, identity,
                         lambda: dict(labels=targets(song, facts, times, quality)), valid,
                         compress=True, single_writer=True)
    return torch.from_numpy(data['labels'])


def _block(channels, dilation):
    return nn.Sequential(nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
                         nn.GELU(), nn.Conv1d(channels, channels, 1))


class Performance(nn.Module):
    """Audio response at 20 ms resolution with a separate metrical baseline."""

    def __init__(self, states=32, channels=64):
        super().__init__()
        self.clock = nn.Sequential(nn.Linear(RHYTHM, 32), nn.GELU(), nn.Linear(32, PERFORMANCE))
        self.sound = nn.Linear(HOP * (SOUND + RHYTHM), channels)
        self.context = nn.Linear(states, channels, bias=False)
        self.blocks = nn.ModuleList(_block(channels, d) for d in (1, 3, 9, 21))
        self.output = nn.Linear(channels, PERFORMANCE*HOP)
        with torch.no_grad():
            self.clock[-1].bias.fill_(-2.)
            self.clock[-1].bias[0] = -.8
            self.output.bias.zero_()

    def forward(self, sound, level, context=None):
        b, n, _ = sound.shape
        sound = sound.float()
        mask = sound[..., -1:]
        level = level.reshape(b, 1, 1).float().expand(-1, n, -1)
        clock = torch.cat((sound[..., SOUND:-1], level * mask), -1)
        prior = self.clock(clock).float()
        features = torch.cat((sound[..., :SOUND], clock), -1)
        grouped = F.pad(features, (0, 0, 0, (-n) % HOP)).reshape(b, -1, HOP*features.size(-1))
        x = self.sound(grouped)
        if context is not None:
            x = x + context
        visible = mask[:, ::HOP].transpose(1, 2).to(x.dtype)
        x = x.transpose(1, 2)
        for layer in self.blocks:
            x = x + layer(x * visible)
        lift = self.output(x.transpose(1, 2)).reshape(b, -1, PERFORMANCE)[:, :n].float()
        return prior, prior.detach() + lift


def loss_and_mass(predictions, target):
    y, weight = target[..., :-1].float(), target[..., -1:].float()
    # Contacts can coexist. Attribute choices are judged *at* an attack;
    # a rest cannot earn points by guessing the absence of chords or Touch.
    any_hit = y[..., :1]
    weights = torch.cat((weight, (weight * any_hit).expand(-1, -1, 5),
                         weight * (y[..., 6:] >= 0)), -1)
    truth = torch.cat((any_hit, y[..., 1:6] / any_hit.clamp_min(.0001), y[..., 6:]), -1).clamp(0., 1.)
    mass = weights.sum((0, 1))
    def evaluate(logits):
        cost = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
        return (cost * weights).sum((0, 1))
    return evaluate(predictions[0]), evaluate(predictions[1]), mass


@torch.no_grad()
def contours(prior, prediction, mask):
    """Separate an accent from a build-up, a held plateau or a resolution.

    Listen at every position. The overlapping time scales are filters, not
    chart segments. A sustained gesture can change through all of them.
    """
    probability = prediction.sigmoid()
    attack = probability[..., :1]
    track = torch.cat((attack, attack * probability[..., 1:6], probability[..., 6:]), -1)
    track = torch.cat((track * mask, mask), -1)
    area = F.pad(track.cumsum(1), (0, 0, 1, 0))
    n = track.shape[1]

    # Convert blurred contacts into approximate rates and spans into
    # coverage. Neither is a quota. Preserve the distinction between them.
    scale = prediction.new_tensor([22.]*len(IMPULSES) + [4.]*len(STATES))
    positions = torch.arange(n, device=area.device)

    def mean(start, stop):
        left = area.index_select(1, (positions+start).clamp_min(0))
        right = area.index_select(1, (positions+stop).clamp_max(n))
        data = right - left
        return torch.log1p(scale * data[..., :-1].clamp_min(0.) / data[..., -1:].clamp_min(1.))

    # All windows touch the query, so their padding cannot create negative
    # evidence by counting the entire batch's trailing silence.
    past = mean(-FPS, 1)
    near = mean(0, FPS//2)
    ahead = mean(0, 2*FPS)
    span = mean(-3*FPS, 3*FPS)
    mean_song = torch.log1p(scale * area[:, -1:, :-1] / area[:, -1:, -1:].clamp_min(1.))
    return torch.cat(((prediction-prior)*.5, near-past, ahead-past, near-span,
                      span-mean_song), -1).tanh() * mask


def development_loss(score, target):
    """Measure how far each role grows or recedes on the recording clock.

    Overlapping 1.6 second averages, compared 1.92 seconds apart. This is
    only a training filter. It never starts, ends or schedules a phrase.
    Never compare across a missing interval or into batch padding.
    """
    width, stride, lag = 80, 12, 8
    span = width + stride * lag
    if target.size(1) < span:
        return score.new_zeros(())
    truth, weight = target[..., :-1].float(), target[..., -1:].float()
    # Never form a contrast by stepping over a partially unobserved span.
    weight = weight * (truth[..., 6:].amin(-1, keepdim=True) >= 0.)
    p = score.float().sigmoid()
    expected = torch.cat((p[..., :1], p[..., :1]*p[..., 1:6], p[..., 6:]), -1)
    values = torch.cat((truth * weight, expected * weight, weight), -1)
    pooled = F.avg_pool1d(values.transpose(1, 2), width, stride).transpose(1, 2)
    mass = pooled[..., -1:]
    average = pooled[..., :-1] / mass.clamp_min(.0001)
    scale = average.new_tensor([22.]*len(IMPULSES) + [4.]*len(STATES))
    a, b = (torch.log1p(part * scale) for part in average.chunk(2, -1))
    diff, prediction = a[:, lag:] - a[:, :-lag], b[:, lag:] - b[:, :-lag]
    cost = F.smooth_l1_loss(prediction, diff, beta=.3, reduction='none')
    pairs = weight.unfold(1, span, stride).amin(-1)
    # Signed error penalizes inventing a peak just as much as missing one.
    # Normalize by supervised time, not by the longest batch row.
    return ((.15 + diff.abs().clamp_max(1.)) * cost * pairs).mean(-1).sum() / pairs.sum().clamp_min(1.)


def _gather(data, at):
    return data.gather(1, at[..., None].expand(-1, -1, data.size(-1)))


def objective(plan, batch, *, validation):
    target = batch['levare_pulse_target']
    if 'levare_pulse_rows' in batch:
        target = target * batch['levare_pulse_rows'][:, None, None]
    prior, score, mass = loss_and_mass((plan['pulse_prior'], plan['pulse_score']), target)
    if validation:
        return dict(levare_phrasing_stats=torch.stack((prior, score, mass)))
    # Put rare motions on a comparable scale to attacks. These are labels
    # from the original chart, not rewards for playing more notes.
    scale = mass.new_tensor((1., .8, 1., 1., 1., 1., 3., 3., 3., 1., 1., 1.))
    loss = ((prior + score) / mass.clamp_min(1.) * scale).mean()
    loss = loss + .29 * development_loss(plan['pulse_score'], target)
    return dict(levare_phrasing_loss=loss, levare_phrasing_mass=mass[0])


def validation_summary(totals):
    baseline, score, mass = totals.tolist()
    measures = {}
    for name, a, b, n in zip(EVENTS, baseline, score, mass):
        if n > 0:
            measures[name] = dict(clock=a/n, music=b/n, improvement=(a-b)/a if a > 0 else None)
    return dict(validation_phrasing=measures)


class Phrasing(nn.Module):
    """A musical forecast shared across branches. Only its reader gets CE
    gradients from the note writer; the forecast must explain human scores.
    """

    def __init__(self, width, hidden, code):
        super().__init__()
        self.perform = Performance(width)
        self.prepare = nn.Linear(CUES, hidden, bias=False)
        self.time = nn.Linear(CUES, width, bias=False)
        # The usual one-beat launch is an extra listening opportunity. Only
        # the actual note parser decides how long a specific slide waits.
        self.arrival = nn.Linear(ARRIVAL, code, bias=False)
        self.action = nn.Linear(ARRIVAL, 10, bias=False)
        self.articulate = nn.Linear(ARRIVAL, width, bias=False)
        for layer in (self.prepare, self.time, self.arrival, self.action, self.articulate):
            nn.init.zeros_(layer.weight)
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    def plan(self, batch, vectors):
        sound, grid = batch['levare_pulse'], batch['levare_pulse_beats']
        valid = sound[..., -1].bool()
        owner = batch['levare_music_beats'].masked_fill(~batch['levare_music_mask'], float('inf'))
        index = torch.searchsorted(owner.contiguous(), grid[:, ::HOP].contiguous(), right=True)
        # Project each landmark once, before expanding from the sparse song
        # timeline onto the higher-rate acoustic grid.
        source = self.perform.context(F.layer_norm(vectors.float(), (vectors.size(-1),)))
        context = _gather(source, (index - 1).clamp_min(0))
        # Difficulty is known before writing. Neither per-chart style, the
        # pressure teacher, nor a previous prediction is an input here.
        level = batch['condition'][:, 0].float() * 15. - 13.5
        prior, score = self.perform(sound, level, context)
        cue = contours(prior, score, valid[..., None].float())
        if not self.training:
            cue *= self.updates.gt(0)
        return dict(pulse_grid=grid.masked_fill(~valid, float('inf')).contiguous(),
                    pulse_cues=cue, pulse_prior=prior, pulse_score=score)

    @staticmethod
    def read(plan, beat):
        grid = plan['pulse_grid']
        right = torch.searchsorted(grid, beat.contiguous(), right=True)
        last = grid.size(1)-1
        hi, lo = right.clamp_max(last), (right-1).clamp_min(0)
        t0 = grid.gather(1, lo)
        t1 = grid.gather(1, hi)
        mix = ((beat - t0) / (t1-t0).clamp_min(1.e-6)).clamp(0., 1.)
        active = (beat >= grid[:, :1]) & ((beat <= t0) | (torch.isfinite(t1) & (right <= last)))
        values = plan['pulse_cues']
        return torch.lerp(_gather(values, lo), _gather(values, hi), mix[..., None]) * active[..., None]

    def before(self, plan, beat):
        cue = self.read(plan, beat)
        return .45 * self.prepare(cue).tanh(), .25 * self.time(cue).tanh()

    def after(self, plan, landing, proposals):
        beat = landing[..., 0]
        pair = self.read(plan, torch.cat((beat, beat + 1.), 1))
        now, launch = pair.chunk(2, 1)
        # The three last fields refer to *previous* notes still in progress
        # at this beat. An unexpected Hold can change the response without
        # promoting a forecast to an observation on subsequent steps.
        occupied = landing[..., 3:6].clamp(0., 1.)
        continuing = now[..., len(IMPULSES):PERFORMANCE] * occupied
        cues = torch.cat((now, launch[..., :PERFORMANCE], continuing), -1)
        query = self.arrival(cues).float()
        match = (proposals.float() * query.unsqueeze(-2)).sum(-1) / query.size(-1)**.5
        vote = F.pad(.6 * (match - match.mean(-1, keepdim=True)).tanh(), (0, 1))
        return vote, .65 * self.action(cues).float().tanh(), .25 * self.articulate(cues).tanh()
