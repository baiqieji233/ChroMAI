"""Bounded, teacher-forced evaluation. Oracle plans never enter generation."""
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from . import local_writing


def compare_reader(model, batch, cache):
    """Replay only the readout when the entire contextual input is identical.

    A new musical plan may alter the transformer input. Those alternatives
    always use the full decoder. Timing, chord and Tap suggestions that only
    touch the final scores can share that work. Reapply the actual head,
    including phase mass normalization, in its original precision and order.
    """
    saved = {}
    normal = model.decode(batch, dict(cache, _readout_probe=saved), incremental=False)

    def score(change):
        trial = {**cache, **change}
        if saved and change.keys() <= {'configuration_groups', 'mute_time_reprise', 'mute_partner', 'mute_alignment'}:
            current = model.group_signal(batch, trial, 0, batch['input_ids'].size(1))
            width = model.config.d_model
            if current is not None and torch.equal(current[..., :width], saved['context']):
                return saved['apply'](current[..., width:], trial, saved['strength'])
        return model.decode(batch, trial, incremental=False)
    return normal, score


def _whole_times(batch, codec, phase_targets):
    """Return exact first choices for every supervised, complete time word.

    The caller is comparing one fixed, authored prefix at a time. The
    decision to start an event is separate. Every integer character, its
    delimiter and its exact fraction have to win before a time is counted.
    """
    labels = batch['labels']
    valid = labels.ne(-100) & batch['token_weights'].gt(0)
    if 'sample_weight' in batch:
        valid &= batch['sample_weight'].reshape(-1, 1).gt(0)
    start = labels.eq(codec.at_id)
    stop = phase_targets[labels.clamp_min(0)] & labels.ne(-100)
    # Pair boundaries inside each row. A truncated or disjoint word can
    # never borrow its last fraction from the next sample.
    offset = torch.arange(labels.size(1), device=labels.device).expand_as(labels)
    left = torch.where(start, offset, -1).cummax(1).values
    previous = torch.where(stop, offset, -1).cummax(1).values
    previous = F.pad(previous[:, :-1], (1, 0), value=-1)

    def whole(mask):
        misses = (~mask).long().cumsum(1)
        return misses.eq(misses.gather(1, left.clamp_min(0)))

    eligible = stop & (left > previous) & whole(valid)

    def matches(logits):
        return eligible & whole(logits.argmax(-1).eq(labels))

    return eligible, matches


def compare(model, dataset, song, song_index, item, batch):
    head = model.local_writing
    local_writing.add_targets(item, dataset._configuration(song_index), song,
                              model.config.future_configuration_policy)
    targets, weights = item['writing_targets'], item['writing_weights']
    valid = weights.gt(0)
    cache = model.encode_audio(batch)
    check_lead = (getattr(model.config, 'levare_preparation', False) and batch.get('group_ready', True)
                  and 'levare_group_facts' in batch and int(model.levare_group.preparation.updates) > 0)
    check_music = (batch.get('group_ready', True) and 'levare_landing' in batch and (
        getattr(model.config, 'levare_phrasing', False) or getattr(model.config, 'levare_reprise', False)))
    music_controls = {}
    if check_lead or check_music:
        # Share exactly the same recording, reference, prefix and conditional
        # controls. Neither arm receives the authored answer for this test.
        plan = cache['levare_plan']
        live = model.levare_group(batch, plan)
        if check_lead:
            muted = model.levare_group(batch, dict(plan, prep_signal=torch.zeros_like(plan['prep_signal'])))
        if check_music:
            # Keep the real song clock and the retained notes unchanged.
            # These interventions run only in the explicit writing probe.
            if getattr(model.config, 'levare_phrasing', False):
                cue = plan['pulse_cues']
                neutral = dict(plan, pulse_cues=torch.zeros_like(cue))
                music_controls['without_phrasing'] = model.levare_group(batch, neutral)
                lengths = torch.isfinite(plan['pulse_grid']).sum(1, keepdim=True).clamp_min(1)
                offset = torch.arange(cue.size(1), device=cue.device)[None] + lengths // 3
                moved = cue.gather(1, (offset % lengths)[..., None].expand_as(cue))
                music_controls['shifted_phrasing'] = model.levare_group(batch, dict(plan, pulse_cues=moved))
                if getattr(model.config, 'levare_interval', False):
                    music_controls['without_interval'] = model.levare_group(batch, dict(plan, mute_interval=True))
                    wave = plan['interval_wave']
                    shifted = wave.gather(1, (offset % lengths)[..., None].expand_as(wave))
                    music_controls['shifted_interval'] = model.levare_group(batch, dict(plan, interval_wave=shifted))
                    neutral = dict(neutral, mute_interval=True)
            if getattr(model.config, 'levare_reprise', False):
                from maichart.levare.group_data import LANDING_WIDTH
                stamp = batch['levare_landing'].clone()
                stamp[..., LANDING_WIDTH:] = 0.
                quiet = dict(batch, levare_landing=stamp)
                music_controls['without_reprise'] = model.levare_group(quiet, plan)
                if getattr(model.config, 'levare_motion_reprise', False):
                    from maichart.levare.reprise import WIDTH as ROLE_WIDTH
                    roles = batch['levare_landing'].clone()
                    roles[..., LANDING_WIDTH + ROLE_WIDTH:] = 0.
                    music_controls['without_motion'] = model.levare_group(dict(batch, levare_landing=roles), plan)
                if 'without_phrasing' in music_controls:
                    music_controls['without_both'] = model.levare_group(quiet, neutral)
        cache = dict(cache, configuration_groups=live)
    predicted = cache['writing_logits'].float().sigmoid()
    ordinary, score = compare_reader(model, batch, cache)
    ordinary = ordinary.float()
    end = max(1, int(np.floor(float(song.end_beat))))
    anchors = np.asarray(item['anchors'])
    shifted = (anchors + max(1, end//2)) % end
    alternate = dataset.writing_features(song, shifted)
    alternate.update(writing_owner=batch['writing_owner'], condition=batch['condition'])
    elsewhere = head.plan(cache['song'], alternate)['writing_logits'].float().sigmoid()
    # Compare on this chart's real supervised features at the same anchors only.
    w = weights * torch.as_tensor((anchors >= 0) & (anchors < end) & (anchors != shifted))[:,None,None]
    errors = Counter(mass=float(w.sum()),
                     local=float(((predicted-targets).square()*w).sum()),
                     other_music=float(((elsewhere-targets).square()*w).sum()))
    labels = batch['labels']
    tiles = torch.as_tensor(batch['tile_ids_cpu'])
    covered = valid.any(-1).any(-1)
    positive = labels.ne(-100) & batch['token_weights'].gt(0) & covered[tiles.clamp_min(0)] & tiles.ge(0)
    layout = positive & model.writing_query_tokens[batch['input_ids']] & ~model.time_tokens[labels.clamp_min(0)]
    masks = {'layout': layout}
    if check_music:
        # Post-time decisions, including non-layout positions omitted from
        # the existing local-writer probe. The reference is the same prefix.
        active = labels.ne(-100) & batch['token_weights'].gt(0)
        masks['first_kind'] = active & model.phase_targets[batch['input_ids']]
        masks['phase'] = active & model.phase_targets[labels.clamp_min(0)]
        if hasattr(model, 'interval_tokens'):
            masks['integer'] = active & torch.isin(labels, model.interval_tokens)
            if 'levare_response' in batch:
                from maichart.levare.responses import FIELDS, LIMIT
                timeline = batch['levare_response']
                available = active & timeline[..., 1+LIMIT:].ne(0.).any(-1)
                for i, field in enumerate(FIELDS):
                    masks['recalled_' + field] = available & timeline[..., 0].eq(i)
        masks['material'] = active & ~model.time_tokens[labels.clamp_min(0)]
        masks['tap_position'] = active & batch['input_ids'].eq(model.group_tap_id)
        if 'levare_partner' in batch:
            support = batch['levare_partner']
            masks['paired_with_evidence'] = active & support[..., :8].ne(0.).any(-1)
            if support.size(-1) > 8:
                masks['approach_with_evidence'] = active & support[..., 8:].ne(0.).any(-1)
    if hasattr(head, 'timing'):
        time_known = valid[:, :, local_writing.TIME_COLUMNS].any(-1).any(-1)
        masks['entry'] = positive & time_known[tiles.clamp_min(0)] & model.writing_time_tokens[batch['input_ids']]
    oracle = torch.where(valid, targets, predicted)
    geometry_logits = cache.get('slide_geometry_logits')
    geometry = geometry_logits.float().sigmoid() if geometry_logits is not None else None
    # Hold the separately learned slide geometry constant in both probes.
    disabled = ({'writing_context': torch.zeros_like(cache['writing_context'])} if geometry is None
                else head.project(torch.zeros_like(predicted), geometry=geometry))
    modes = {'predicted': None, 'authored_hint': head.project(oracle, geometry=geometry),
             'disabled': disabled}
    for name, control in music_controls.items():
        modes[name] = dict(configuration_groups=control)
    if 'levare_response' in batch:
        modes['without_time_reprise'] = dict(mute_time_reprise=True)
        for name in ('without_both', 'without_reprise'):
            if name in modes:
                modes[name]['mute_time_reprise'] = True
    if 'levare_partner' in batch:
        modes['without_partner'] = dict(mute_partner=True)
        if getattr(model.config, 'levare_alignment', False):
            modes['without_alignment'] = dict(mute_alignment=True)
        for name in ('without_both', 'without_reprise', 'without_motion'):
            if name in modes:
                modes[name]['mute_partner'] = True
                modes[name]['mute_alignment'] = True
    if check_lead:
        modes['without_preparation'] = dict(configuration_groups=muted)
        trusted = batch['levare_group_weight'] > 0
        errors.update(lead_count=int(trusted.sum()),
                      lead_before=int(((live['initial_choice'] != muted['initial_choice']) & trusted).sum()),
                      lead_after=int(((live['choice'] != muted['choice']) & trusted).sum()))
    metrics = {}
    whole_time = check_music and hasattr(model, 'interval_tokens')
    if whole_time:
        included, matches = _whole_times(batch, model.codec, model.phase_targets)
        baseline = matches(ordinary)
        errors.update(clock_count=int(included.sum()), clock_hit=int(baseline.sum()))
    counts = {key: int(mask.sum()) for key, mask in masks.items()}
    for name, change in modes.items():
        logits = ordinary if change is None else score(change).float()
        losses = F.cross_entropy(logits.flatten(0,1), labels.flatten(), ignore_index=-100,
                                 reduction='none').reshape_as(labels)
        if whole_time and name in ('without_time_reprise', 'without_interval', 'without_reprise',
                                    'without_both', 'shifted_interval', 'without_phrasing'):
            control = matches(logits)
            errors['clock_gain_' + name] = int((baseline & ~control).sum())
            errors['clock_loss_' + name] = int((control & ~baseline).sum())
        # Transfer all sums together. No repeated count or device wait per
        # token category on every alternative in the probe.
        sums = torch.stack([losses.masked_fill(~mask, 0.).sum() for mask in masks.values()])
        for role, total in zip(masks, sums.tolist(), strict=True):
            metrics[f'{name}_{role}'] = Counter(count=counts[role], nll=total)
    return ordinary, errors, metrics


def summarize(errors, metrics, windows):
    mass = errors['mass']
    summary = dict(windows=windows, feature_weight=mass,
                plan_brier={k:errors[k]/mass if mass else None for k in ('local','other_music')},
                execution={k:dict(tokens=v['count'], mean_nll=v['nll']/v['count'] if v['count'] else None)
                           for k,v in metrics.items()},
                scope='teacher_forced_same_prefix; authored_hint_is_diagnostic_only')
    if 'lead_count' in errors:
        gains = {}
        for role in ('layout', 'entry'):
            scores = summary['execution']
            prediction = scores.get('predicted_' + role, {}).get('mean_nll')
            control = scores.get('without_preparation_' + role, {}).get('mean_nll')
            if prediction is not None and control is not None:
                gains[role] = control - prediction
        summary['preparation'] = dict(groups=errors['lead_count'], changed_before=errors['lead_before'],
                                      changed_after=errors['lead_after'], nll_improvement=gains)
    if 'clock_count' in errors:
        controls = {key.removeprefix('clock_gain_'): dict(
            helped=int(value), hurt=int(errors['clock_loss_' + key.removeprefix('clock_gain_')]))
            for key, value in errors.items() if key.startswith('clock_gain_')}
        summary['complete_time'] = dict(count=int(errors['clock_count']), hits=int(errors['clock_hit']),
                                        compared_with=controls)
    for name in ('without_phrasing', 'shifted_phrasing', 'without_reprise', 'without_motion', 'without_partner', 'without_alignment',
                 'without_interval', 'shifted_interval', 'without_time_reprise', 'without_both'):
        gains = {}
        for role in ('first_kind', 'phase', 'integer', 'material', 'tap_position',
                     'recalled_integer', 'recalled_phase', 'recalled_hold', 'recalled_slide', 'paired_with_evidence',
                     'approach_with_evidence'):
            scores = summary['execution']
            prediction = scores.get('predicted_' + role, {}).get('mean_nll')
            control = scores.get(name + '_' + role, {}).get('mean_nll')
            if prediction is not None and control is not None:
                gains[role] = control - prediction
        if gains:
            summary.setdefault('music_nll_improvement', {})[name] = gains
    return summary
