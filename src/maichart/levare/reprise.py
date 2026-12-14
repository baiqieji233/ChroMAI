"""What did we do the last time the *music* went this way?

At a decided timestamp compare two reads of the same finished events, with
and without the sound. Only the difference is offered to the note writer.
The melody may look ahead. The chart, even in a teacher-forced batch, cannot.
"""
from collections import OrderedDict
import json

import numpy as np
import torch
from torch import nn

from maichart.composer_v2.motion_writing import CONTACT, EVENT_FIELDS, PATHS, SHAPES
from .cache import read_or_build
from .group_data import PARALLEL_INDEX as FIELD, REFERENCE_COMMIT
from . import partners, relative_motion, responses


POLICY = 'levare_reprise_contrast_v1'
# Rolling resource bound, never a phrase boundary. Extra rows let an event
# at the oldest address describe how the player arrived there.
LIMIT = 768
LEAD = relative_motion.LEAD
PROBES = np.asarray((0., .5, 1., 1.5, 2., 3.))
ROUTES = tuple(dict.fromkeys(SHAPES.values()))
ROLES = (*CONTACT[:6], *('slide_' + shape for shape in ROUTES))
VALUES = tuple(EVENT_FIELDS.index(name) for name in ROLES)
CONTEXT = EVENT_FIELDS[:EVENT_FIELDS.index('slide_' + PATHS[0])]
WIDTH = len(VALUES) + 1


def _unit(x):
    return x / np.sqrt(np.einsum('...i,...i->...', x, x))[..., None].clip(min=1.e-5)


class SoundMap:
    """One small CPU index over the existing recording. No note statistics."""

    def __init__(self, audio):
        self.times = np.asarray(audio.mel_times_sec, np.float64)
        mel = np.asarray(audio.mel, np.float32)
        if mel.ndim != 2 or len(mel) != len(self.times) or mel.shape[1] != 98:
            raise ValueError('乐句呼应需要与录音对齐的 96 频带、起音和能量缓存')
        if not len(mel):
            self.frames = np.zeros((1, 3 * (12 + 12 + 2)), np.float32)
            return
        bands = mel[:, :96].reshape(len(mel), 12, 8)
        attack = np.diff(bands, axis=0, prepend=bands[:1]).clip(min=0)
        frame = np.column_stack((bands.mean(-1), attack.mean(-1), mel[:, 96:]))
        # Normalize over the recording, never at ground-truth note locations.
        mean = frame.mean(0, dtype=np.float64)
        std = frame.std(0, dtype=np.float64).clip(min=.01)
        acc = np.vstack((np.zeros(len(mean)), ((frame-mean)/std).cumsum(0)))
        # Compare the lead-in, attack and sustain separately at each probe.
        bounds = np.searchsorted(self.times, self.times[:, None] + [-.04, 0., .06, .15] - 1.e-6)
        spans = np.diff(bounds, axis=1).clip(min=1)
        parts = np.diff(acc[bounds], axis=1) / spans[:, :, None]
        vectors = _unit(parts.reshape(len(mel), -1).clip(-4, 4).astype(np.float32))
        # After standardization, two digitally silent passages would look
        # deceptively similar. Keep the wait before a sounding Slide usable.
        sounding = np.r_[0, np.cumsum(np.any(mel[:, :96] != 0., axis=-1))]
        vectors[sounding[bounds[:, -1]] == sounding[bounds[:, 0]]] = 0.
        self.frames = np.vstack((vectors / np.float32(np.sqrt(len(PROBES))),
                                 np.zeros((1, vectors.shape[-1]), np.float32)))

    def at(self, clock, beats):
        # Integrate tempo changes, including one within a Slide wait. These
        # are listening positions; they do not quantize, pad or cut the chart.
        seconds = clock.at_floats(beats[:, None] + PROBES)
        frames = np.searchsorted(self.times, seconds - 1.e-6)
        frames[seconds < 0] = len(self.times)
        return seconds[:, 0], self.frames[frames].reshape(len(beats), -1)


def _weights(scores, mask):
    scores[~mask] = -100.
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores[~mask] = 0.
    scores /= scores.sum(axis=-1, keepdims=True).clip(min=1.)
    return scores


def _read(seconds, beats, music, rows, start=0, *, motion=False, spans=None, partner=False, alignment=False):
    """Same sliding read in the loader and after an autoregressive F: token.

    An event's key is made only from its timestamp and its two predecessors.
    Its *value* becomes visible strictly later. Only reduce against earlier
    values, never center over chart-wide labels or use planned answers.
    """
    role_width = WIDTH + (relative_motion.PADS if motion else 0)
    pairs_stop = role_width + (partners.WIDTH if partner else 0)
    immediate = pairs_stop + (relative_motion.PADS if alignment else 0)
    width = immediate + (responses.WIDTH if spans is not None else 0)
    result = np.zeros((len(beats) - start, width), np.float32)
    if len(beats) < 2 or start == len(beats):
        return result
    ids = np.arange(len(beats))
    gap = np.log1p(10. * np.diff(seconds, prepend=seconds[0]).clip(min=0)).astype(np.float32)
    context = rows[:, :len(CONTEXT)].astype(np.float32, copy=False)
    history = np.column_stack((np.roll(context, 1, 0), np.roll(context, 2, 0), np.roll(gap, 1)))
    history[:2] = 0.
    history = _unit(history)
    bodies = np.ascontiguousarray(rows[:, VALUES], dtype=np.float32)
    valid = rows[:, FIELD['valid']] > 0
    timing = responses.sources(beats, spans, valid) if spans is not None else None
    layout = relative_motion.contacts(rows) if motion else None
    if alignment:
        history_shape = relative_motion.approach_history(seconds, np.where(layout[1], layout[0], 0))
    # Keep the matrix bounded on unusually long/dense songs. The extra
    # columns in a block are masked before either softmax.
    for lo in range(start, len(beats), 256):
        hi = min(lo+256, len(beats))
        i, j = slice(lo, hi), slice(max(0, lo-LIMIT), hi)
        keep = ((ids[i, None] - ids[j] <= LIMIT) & (ids[i, None] > ids[j]) &
                (seconds[i, None] - seconds[j] > .65) & valid[j])
        prior = (history[i] @ history[j].T - 2. * np.abs(gap[i, None] - gap[j])
                 + .75 * np.cos((beats[i, None] - beats[j]) * (2*np.pi)).astype(np.float32))
        similarity = music[i] @ music[j].T
        dst = result[lo-start:hi-start]
        if motion:
            # _weights normalizes its argument in place, so share the raw
            # comparison before either of the two role reads below.
            dst[:, WIDTH:role_width] = relative_motion.direction(prior, similarity, keep, seconds, ids[i], ids[j], layout)
        if partner:
            dst[:, role_width:pairs_stop] = partners.conditional(prior, similarity, keep, seconds, ids[i], ids[j], layout)
        if alignment:
            dst[:, pairs_stop:immediate] = relative_motion.sequence(
                prior, similarity, keep, seconds, ids[i], ids[j], layout, history_shape)
        similar = _weights(prior + 24. * similarity, keep)
        ordinary = _weights(prior, keep)
        if timing is not None:
            dst[:, immediate:] = responses.collect(timing[j], keep, similarity, similar, ordinary, ids[i], ids[j])
        similar -= ordinary
        diff = similar @ bodies[j]
        # Identical earlier roles and uniform music have exactly zero vote.
        diff[np.abs(diff) < 1.e-6] = 0.
        dst[:, :WIDTH-1] = diff
        dst[:, WIDTH-1] = np.where(keep, similarity, -1.).max(-1).clip(0., 1.)
    return result


def _sound(dataset, song):
    # The full recording is identical across candidate drafts. Their notes
    # and clocks are not. Never keep an in-progress draft in this cache.
    audio = song.audio
    identity = audio.identity.get('audio_sha256')
    if not identity:
        return SoundMap(audio)
    if getattr(dataset, '_reprise_audio', None) != identity:
        dataset._reprise_sound = SoundMap(audio)
        dataset._reprise_audio = identity
    return dataset._reprise_sound


def _timed(dataset):
    return bool(getattr(dataset, 'response', False) or getattr(dataset, 'interval', False))


def _approved(dataset, song, timestamps, rows):
    """The writer may see a problem in its prefix without using it as an example."""
    from maichart.training.quality_annotations import region_component_weights, zero_unmarked_region_weights
    quality = getattr(song, 'quality', None) or {}
    if not quality:
        return rows
    restricted = quality.get('unmarked_weight') == 0
    allowed = np.full(len(timestamps), not restricted, dtype=bool)
    excluded = np.zeros_like(allowed)
    timed = _timed(dataset)
    for region in quality.get('regions', ()):
        here = (timestamps >= float(region['start_sec'])) & (timestamps < float(region['end_sec']))
        if restricted:
            positive = zero_unmarked_region_weights(region)
            if (min(positive) if timed else positive[1]) > 0:
                allowed |= here
        weight = region_component_weights(region)
        if (region.get('label') == 'problem' or region.get('training_use') == 'none'
                or (min(weight) if timed else weight[1]) <= 0):
            excluded |= here
    if (quality.get('label') in ('excluded', 'negative') or float(quality.get('weight', 1.)) <= 0
            or restricted and getattr(dataset, 'reviewed_reference_policy', 'approved_only') == 'off'):
        allowed[:] = False
    if allowed.all() and not excluded.any():
        return rows
    result = rows.copy()
    result[~allowed | excluded] = 0.
    return result


def table(dataset, song, points, rows, begin, end):
    motion = bool(getattr(dataset, 'motion_reprise', False))
    timed = _timed(dataset)
    width = WIDTH + (relative_motion.PADS if motion else 0) + (responses.WIDTH if timed else 0)
    version = relative_motion.POLICY if motion else POLICY
    partner = bool(getattr(dataset, 'partner', False))
    alignment = bool(getattr(dataset, 'alignment', False))
    if partner:
        version += '_' + partners.POLICY
        width += partners.columns(alignment)
    if alignment:
        version += '_' + relative_motion.SEQUENCE_POLICY
    if timed:
        version += '_' + responses.POLICY

    def build():
        lead = relative_motion.SEQUENCE_LEAD if alignment else LEAD
        lo = max(0, begin - LIMIT - lead) if not key else 0
        hi = end if not key else len(points)
        beats = np.fromiter((float(p.beat) for p in points[lo:hi]), np.float64)
        seconds, music = _sound(dataset, song).at(song.clock, beats)
        part = _approved(dataset, song, seconds, np.asarray(rows[lo:hi]))
        spans = responses.lengths(points[lo:hi]) if timed else None
        values = _read(seconds, beats, music, part, 0 if key else begin-lo, motion=motion, spans=spans,
                       partner=partner, alignment=alignment)
        return dict(values=values.astype(np.float16))

    def valid(arrays):
        x = arrays['values']
        return (x.dtype == np.float16 and x.shape == (len(points), width)
                and np.isfinite(x).all() and np.abs(x).max(initial=0) <= 1.001)

    key = None
    if points is song.points and song.chart_sha256 and song.audio.identity.get('audio_sha256'):
        key = (song.chart_sha256, song.difficulty, dataset.group_schema, REFERENCE_COMMIT,
               json.dumps((song.audio.identity, song.quality), default=str, sort_keys=True),
               getattr(dataset, 'reviewed_reference_policy', 'approved_only'),
               tuple(song.clock.beats), tuple(song.clock.bpms), float(song.clock.seconds[0]))
        if motion or timed:
            key += (POLICY, version)
    if not key:
        return build()['values']
    if not hasattr(dataset, '_reprise_tables'):
        dataset._reprise_tables = OrderedDict()
    cache = dataset._reprise_tables
    if key not in cache:
        cache[key] = read_or_build(dataset.cache_dir, version, key, build, valid,
                                   compress=True, single_writer=True)['values']
        if len(cache) > 64:
            cache.popitem(last=False)
    cache.move_to_end(key)
    return cache[key][begin:end]


def prefix(dataset, song, points, rows):
    count = LIMIT + (relative_motion.SEQUENCE_LEAD if getattr(dataset, 'alignment', False) else LEAD)
    beats = tuple(float(p.beat) for p in points[-count:])
    retained = _approved(dataset, song, song.clock.at_floats(beats), np.asarray(rows[-count:]))
    source = (_sound(dataset, song), beats, tuple(retained))
    if _timed(dataset):
        source += (tuple(points[-count:]),)
    return source


class RepriseMemory:
    """Candidate-owned committed rows. Rewinds discard every rolled-back row."""

    def __init__(self, clock, source, *, motion=False, partner=False, alignment=False, codec=None):
        self.clock = clock
        self.motion = motion
        self.partner = partner
        self.alignment = alignment
        if partner:
            self.pairs = []
            self.pending_pair = None
        self.sound, beats, rows = source[:3]
        self.beats = list(beats)
        self.rows = list(rows)
        self.timed = len(source) > 3
        if self.timed:
            self.codec = codec
            self.points = list(source[3])
            self.spans = responses.lengths(self.points).tolist()
            self.pending = None
            initial = ((), (), ())
            if self.points:
                # Rebuild the last committed suggestion after a context
                # refresh. Do not append a second copy of the same event.
                b = np.asarray(beats, np.float64)
                seconds, music = self.sound.at(clock, b)
                table = _read(seconds, b, music, np.asarray(rows), len(b)-1, spans=np.asarray(self.spans))
                initial = responses.proposals(codec, self.points, len(b)-1, self.points[-1].beat,
                                              table[0, -responses.WIDTH:].astype(np.float16))
            self.responses = [initial]

    def append(self, beat, row, event=None):
        if self.partner:
            self.pairs.append(self.pending_pair)
            self.pending_pair = None
        self.beats.append(float(beat))
        self.rows.append(row)
        if self.timed:
            self.points.append(event)
            self.spans.append([float(v or 0.) for v in responses.durations(event.note_text)])
            self.responses.append(self.pending or ((), (), ()))
            self.pending = None

    def pop(self):
        if self.partner:
            self.pending_pair = self.pairs.pop()
        self.beats.pop()
        self.rows.pop()
        if self.timed:
            # Undo can retain the proposed time while rewriting its atoms.
            # Its original, prefix-only duration hints remain valid until the
            # time itself changes and at() supplies a new set.
            self.pending = self.responses.pop()
            self.spans.pop()
            self.points.pop()

    def at(self, beat):
        if self.partner:
            self.pending_pair = None
        if not self.rows:
            if self.timed:
                self.pending = None
            return [0.] * (WIDTH + (relative_motion.PADS if self.motion else 0))
        size = LIMIT + (relative_motion.SEQUENCE_LEAD if self.alignment else LEAD)
        beats = np.asarray([*self.beats[-size:], float(beat)], np.float64)
        rows = np.asarray([*self.rows[-size:], np.zeros_like(self.rows[-1])])
        seconds, music = self.sound.at(self.clock, beats)
        spans = np.asarray([*self.spans[-size:], (0., 0.)]) if self.timed else None
        result = _read(seconds, beats, music, rows, len(beats) - 1, motion=self.motion, spans=spans,
                       partner=self.partner, alignment=self.alignment)
        answer = result[0].astype(np.float16)
        if self.timed:
            self.pending = responses.proposals(self.codec, self.points, len(self.points), beat, answer[-responses.WIDTH:])
            answer = answer[:-responses.WIDTH]
        if self.partner:
            n = partners.columns(self.alignment)
            self.pending_pair = answer[-n:]
            answer = answer[:-n]
        return answer.tolist()


class Reprise(nn.Module):
    """Learn when to echo and when to vary a musical response.

    Two slopes per role, interpolated by acoustic similarity. No intercept,
    position, hand, sampled confidence, or route direction. Starting from
    an existing writer preserves its probabilities exactly at step zero.
    """

    def __init__(self):
        super().__init__()
        self.slopes = nn.Parameter(torch.zeros(2, len(VALUES)))
        columns = [*range(5), *([5]*5), *(6 + ROUTES.index(s) for s in SHAPES.values())]
        self.register_buffer('columns', torch.tensor(columns, dtype=torch.long), persistent=False)

    def forward(self, evidence):
        similarity = evidence[..., -1:].float().clamp(0., 1.)
        gain = torch.lerp(self.slopes[0].float(), self.slopes[1].float(), similarity)
        # The nearest match on an unrelated passage can still be top-ranked.
        # Bound its effect *outside* tanh so learned slopes cannot undo this.
        change = .8 * similarity.square() * torch.tanh(64. * gain * evidence[..., :-1].float())
        # The group writer reserves the first eight addresses for pads and
        # its last one for every other token, including timing and duration.
        return nn.functional.pad(change.index_select(-1, self.columns), (8, 1))


def validation_totals(model, batch, output, *, motion=False, partner=False, alignment=False):
    """Paired probes at fixed times and prefixes, no second decode.

    Subtract the final musical contribution from the same five kind scores.
    This tests the readout, not a hypothetical retraining or full generation.
    Count both directions of a changed top choice. The no-signal events stay
    in the denominator, so abstaining cannot inflate the reported coverage.
    """
    addresses = batch['levare_group_index']
    rows = torch.arange(addresses.size(0), device=addresses.device)[:, None].expand_as(addresses)
    positions = batch.get('loss_positions')

    def scored(x):
        flat = x.reshape(-1)
        return flat if positions is None else flat.index_select(0, positions)

    readout = output['levare_motion_bias' if motion else 'levare_reprise_bias']
    kinds = model.rim_button_ids if motion else model.reprise_kind_ids
    if kinds.numel() < 2 or motion and kinds.numel() != 8:
        return readout.new_zeros(4)
    scores = output['logits'].reshape(-1, model.codec.vocab_size).index_select(-1, kinds).float()
    target = scored(batch['labels'])[:, None] == kinds
    observed = scored(batch['token_weights']) > 0
    if 'sample_weight' in batch:
        observed &= batch['sample_weight'].index_select(0, scored(rows)) > 0
    prior_token = scored(batch['input_ids'])
    queried = (prior_token.eq(model.group_tap_id) if motion
               else model.phase_targets.index_select(0, prior_token))
    eligible = observed & queried & target.any(-1)
    if partner or alignment:
        assert motion
        bundle = batch['levare_partner']
        support = (bundle[..., 8:] if alignment else bundle[..., :8]).reshape(-1, 8)
        if positions is not None:
            support = support.index_select(0, positions)
        eligible &= support.ne(0.).any(-1)
        bias = model.levare_group.alignment(support) if alignment else model.levare_group.partner(support)
    else:
        group = ((scored(addresses) - 1).clamp_min(0) // 2).clamp_max(readout.size(1) - 1)
        bias = readout[scored(rows), group].float()
        if not motion:
            bias = bias.index_select(-1, model.reprise_kind_columns)
    bias *= float(batch.get('intent_strength', 1.))
    prior = scores - bias
    correct = target.gather(-1, scores.argmax(-1, keepdim=True)).flatten()
    old = target.gather(-1, prior.argmax(-1, keepdim=True)).flatten()
    gain = ((scores.log_softmax(-1) - prior.log_softmax(-1)) * target).sum(-1)
    return torch.stack((eligible.sum(), (eligible & ~old & correct).sum(),
                        (eligible & old & ~correct).sum(), gain.masked_fill(~eligible, 0.).sum()))


def validation_summary(totals, *, motion=False, partner=False, alignment=False):
    count, helped, hurt, gain = totals.tolist()
    key = ('validation_alignment_' if alignment else 'validation_partner_' if partner
           else 'validation_motion_reprise_' if motion else 'validation_reprise_')
    return {key+'count': int(count), key+'helped': int(helped), key+'hurt': int(hurt),
            key+'gain': gain / count if count else None}
