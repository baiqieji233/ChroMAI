"""Read-only estimate of how much local demonstrations change the writer.

Keep the ordinary, music-led output as the measured prediction. The second
readout is deliberately privileged. It quantifies a shortcut, not quality.
"""
from collections import Counter, defaultdict
import hashlib
import json

import torch
from torch.nn import functional as F

from maichart.composer_v2.writing_probe import compare_reader
from .author_context import STROKES
from .data import _quality_curve
from .group_data import HISTORY, movement_starts


def paired_readout(model, batch, starts):
    """Apply a witnessed action only at the current, already timed event."""
    if model.training or torch.is_grad_enabled() or not model.config.levare_author_context:
        raise ValueError('构思示范对照只用于带成稿记忆的 Levare v2 离线评估。')
    reader = model.levare_group
    cache = model.encode_audio(batch)
    plan = cache['levare_plan']
    live = reader(batch, plan)
    ordinary, replay = compare_reader(model, batch, dict(cache, configuration_groups=live))
    facts = batch['levare_group_facts'][:, HISTORY:]
    weights = batch['levare_group_weight'][:, :-1] * facts[..., -1] * batch['sample_weight'][:, None]
    strokes = batch['levare_author'][:, 1:, -len(STROKES):]
    code = reader._demonstration(facts, weights, strokes, starts)
    trial = reader(dict(batch, levare_group_override=F.pad(code, (0, 0, 0, 1))), plan)
    # Preserve the transformer's input, every pre-time vote, and the final
    # end-of-chart query. Only copy the post-time action output for supported
    # events, exactly as in the v2 training demonstration.
    delta = live['delta'].clone()
    width = model.config.d_model
    post = delta[:, 1:-1:2, width:]
    post.copy_(torch.where((weights > 0)[..., None], trial['delta'][:, 1:-1:2, width:], post))
    assisted = replay(dict(configuration_groups=dict(live, delta=delta)))
    return ordinary.float(), assisted.float()


class FinetuneProbe:
    """Token-weighted totals plus recording-level pairs for matched comparisons."""

    def __init__(self, model):
        self.model = model
        self.groups = {key: torch.tensor([s.startswith(prefix) for s in model.codec.tokens])
                       for key, prefix in [('kind', 'N:'), ('pad', 'P:'), ('route', 'S:'), ('duration_value', 'V:')]}
        self.by_audio = defaultdict(Counter)
        self.all = Counter()
        self.windows = 0
        self.last_song = None
        self.cohort = hashlib.sha256(json.dumps(model.codec.tokens).encode())

    def measure(self, batch, dataset, song, begin, end):
        # A checkpoint can exclude a chart, use a different prefix or assign a
        # different weight. Give the caller a way to reject mismatched totals.
        self.cohort.update(json.dumps([song.audio.identity['audio_sha256'], song.chart_sha256,
                                      int(song.difficulty), float(song.level), int(begin), int(end)]).encode())
        for key in ('input_ids', 'labels', 'token_weights', 'sample_weight'):
            self.cohort.update(batch[key].numpy().tobytes())
        if self.last_song is not song:
            times = song.clock.at_floats([float(p.beat) for p in song.points])
            self.starts = torch.from_numpy(movement_starts(
                dataset._facts(song), _quality_curve(song, times) > 0,
                legacy_supervision=dataset.legacy_supervision))
            self.last_song = song
        ordinary, assisted = paired_readout(self.model, batch, self.starts[None, begin:end])
        weights = batch['token_weights'] * batch['sample_weight'][:, None]
        valid = batch['labels'].ne(-100) & weights.gt(0)
        y, weight = batch['labels'][valid], weights[valid]
        # Restrict the extra softmax work to scored targets, never the history.
        primary = ordinary[valid]
        logp = primary.log_softmax(-1)
        actual = F.nll_loss(logp, y, reduction='none')
        hinted = F.cross_entropy(assisted[valid], y, reduction='none')
        if not torch.isfinite(actual).all() or not torch.isfinite(hinted).all():
            raise ValueError('构思示范对照出现非有限值。')
        confidence, guess = logp.max(-1)
        confidence = confidence.exp()
        wrong = guess.ne(y)
        timing = self.model.time_tokens[y]
        masks = {k: v[y] & ~timing for k, v in self.groups.items()}
        masks['layout_other'] = ~timing & ~torch.stack(list(masks.values())).any(0)
        masks.update(layout=~timing, time=timing)
        values = Counter()
        for key, mask in masks.items():
            w = weight * mask
            values[key, 'mass'] = float(w.sum())
            values[key, 'cost'] = float((actual * w).sum())
            values[key, 'assisted'] = float((hinted * w).sum())
            values[key, 'miss'] = float((wrong * w).sum())
            values[key, 'miss_cost'] = float((actual * wrong * w).sum())
            values[key, 'confidence'] = float((confidence * w).sum())
        self.all.update(values)
        self.by_audio[song.audio.identity['audio_sha256']].update(values)
        self.windows += 1
        return ordinary

    def summary(self):
        def report(totals):
            result = {}
            for (key, field), mass in totals.items():
                if field == 'mass' and mass > 0:
                    actual = totals[key, 'cost'] / mass
                    hinted = totals[key, 'assisted'] / mass
                    miss = totals[key, 'miss']
                    result[key] = dict(mass=mass, unassisted_ce=actual, local_demo_ce=hinted,
                                       benefit=actual - hinted, top1=1. - miss / mass,
                                       mean_top_probability=totals[key, 'confidence'] / mass,
                                       ce_on_misses=totals[key, 'miss_cost'] / miss if miss else None)
            return result
        return dict(windows=self.windows, recordings=len(self.by_audio), cohort_sha256=self.cohort.hexdigest(),
                    scope='Same authored prefix, predicted global plan, no dropout. Quality-weighted CE. '
                          'The privileged local readout is diagnostic only and never selects a checkpoint.',
                    metrics=report(self.all), by_audio={k: report(v) for k, v in self.by_audio.items()})
