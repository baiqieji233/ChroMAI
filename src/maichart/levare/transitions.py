"""Train the existing writer to distinguish a departure from a plausible repeat.

Targets are chart-side only. Nothing in this file runs during generation.
"""
import numpy as np
import torch
from torch.nn import functional as F

from .continuity import previous_kind
from .group_data import PARALLEL_INDEX
from .groups import ACTION_GAIN, KINDS


def targets(song, facts, codec, times, approved, *, begin=0, end=None):
    """One prefix hypothesis per event, independent of loader boundaries."""
    # With a substituted prefix only establish a pattern after enough new
    # authored events. Never compare the writer against the missing prefix.
    facts, times = facts[begin:end], times[begin:end]
    trusted = approved[begin:end] & (facts[:, PARALLEL_INDEX['valid']] > 0)
    first = np.fromiter((codec._encode_note_text(p.note_text)[0] for p in song.points[begin:end]), np.int64)
    chord = facts[:, PARALLEL_INDEX['chord']] > 0
    expected = previous_kind(times, first, chord, trusted)
    # A comparable alternative must actually have occurred under a similar
    # approach. Include prior occupancy, never the target's own Hold or Slide.
    state = chord.astype(np.int64)
    for key in ('holding', 'waiting', 'tracing'):
        state = 2 * state + (facts[:, PARALLEL_INDEX[key]] > 0)
    classes = np.full(codec.vocab_size, -1, dtype=np.int64)
    for i, kind in enumerate(KINDS):
        if 'N:' + kind in codec.ids:
            classes[codec.ids['N:' + kind]] = i
    prior = np.where((expected >= 0) & trusted, classes[expected.clip(min=0)], -1)
    gap = np.diff(times, prepend=0.)
    return np.column_stack((prior, classes[first], np.rint(gap * 1000), np.roll(state, 1))).astype(np.int64)


def attach(item, rows, codec):
    """Pair only human targets in this view. A missing peer is not a negative."""
    size = len(rows)
    labels = item['labels'].numpy()
    pos = np.flatnonzero(labels == codec.phase_id) + 2
    if len(pos) != size or np.any(pos >= len(labels)):
        raise ValueError('配置转折目标与首音位置不一致')
    prior, actual, gap, state = rows.T
    valid = (prior >= 0) & (actual >= 0) & (gap > 0) & (item['levare_group_weight'].numpy()[:-1] > 0)
    if item.get('mechanics_only') or float(item.get('sample_weight', 1.)) <= 0:
        valid.fill(False)
    peer = np.zeros(size, np.int64)
    # Prefer nearby, similar real speeds. Only the target construction sees
    # both outcomes, never the input, proposal rank or autoregressive state.
    changed = valid & (prior != actual)
    if changed.any() and (valid & ~changed).any():
        i = np.flatnonzero(changed)
        j = np.flatnonzero(valid & ~changed)
        diff = np.abs(gap[i, None] - gap[j])
        matches = ((prior[i, None] == prior[j]) & (state[i, None] == state[j])
                   & (diff * 5 <= np.minimum(gap[i, None], gap[j])))
        distance = diff + np.abs(i[:, None] - j) * .1
        # Each transition gets at most one counterpart. Do not repeatedly
        # train a single easy continuation against every change in a slice.
        left, right = np.nonzero(matches)
        for k in np.argsort(distance[left, right], kind='stable'):
            a, b = i[left[k]], j[right[k]]
            if not peer[a] and not peer[b]:
                peer[a], peer[b] = b + 1, a + 1
    # +1 encodes missing predictions and padding as zero.
    item['levare_turns'] = torch.from_numpy(np.column_stack(
        (pos, np.where(valid, prior + 1, 0), actual.clip(min=0), peer)))


def candidate_advice(group, output, gain):
    """First-kind columns of ConfigurationGroups._action_delta for all slots."""
    proposals = output['prepared'][1][:, :-1]
    advice = ACTION_GAIN * group.write_action(proposals * gain[..., None])[..., 8:8+len(KINDS)].float().tanh()
    chosen = output['choice'][:, :-1]
    live = advice.gather(2, chosen[..., None, None].expand(-1, -1, 1, len(KINDS)))
    return advice, live


def objective(group, batch, logits, output, kind_ids):
    """Use the real post-time scores without a second Transformer pass.

    Separate what a proposal can express from when it should win. The second
    witnessed outcome affects coverage only, never the ranking at this onset.
    """
    rows = batch['levare_turns']
    if not rows.numel() or not logits.numel():
        return logits.new_zeros((), dtype=torch.float32)
    pos, expected, actual, peer = rows.unbind(-1)
    pos = pos + torch.arange(len(pos), device=pos.device)[:, None] * batch['labels'].size(1)
    if 'loss_positions' in batch:
        pos = torch.searchsorted(batch['loss_positions'], pos).clamp_max(logits.size(0) - 1)
    scores = logits.reshape(-1, logits.size(-1))[pos[..., None], kind_ids.clamp_min(0)].float()
    scores = scores.masked_fill(kind_ids < 0, -1.e4)
    weight = batch['levare_group_weight'][:, :-1].float()
    if 'sample_weight' in batch:
        weight = weight * batch['sample_weight'][:, None]
    if 'mechanics_rows' in batch:
        weight = weight * ~batch['mechanics_rows'][:, None]
    scale = weight.sum().clamp_min(1.)
    weight = weight * (expected > 0)
    other = (peer - 1).clamp_min(0)
    paired = torch.minimum(weight, weight.gather(1, other)) * (peer > 0)
    rival = actual.gather(1, other)
    # Comparing the same two kinds at two different onsets cancels any
    # constant preference for changing (or for simply repeating).
    def margin(s, left, right):
        return (s.gather(-1, left[..., None]) - s.gather(-1, right[..., None])).squeeze(-1)
    odds = margin(scores, actual, rival)
    contrast = F.softplus(.5 - odds - odds.gather(1, other))
    # Ordinary CE for both outcomes keeps the relative task calibrated.
    first = -scores.log_softmax(-1).gather(-1, actual[..., None]).squeeze(-1)
    ranks = output['turn_scores'][:, :-1].float()
    advice, live = candidate_advice(group, output, ranks[..., -1:].sigmoid())
    # Distinct slots may represent two witnessed outcomes, without assigning
    # any slot a permanent meaning. Unpaired cases have no diversity penalty.
    support = margin(advice,
                     actual[..., None].expand_as(advice[..., 0]),
                     rival[..., None].expand_as(advice[..., 0]))
    # The two endpoints use different slots even for tied candidates.
    ordered = support.sort(dim=-1).values
    coverage = .5 * (F.softplus(.5 - ordered[..., -1]) + F.softplus(.5 + ordered[..., 0]))
    # Rank by the likelihood of the chart's actual first kind. The shared
    # decoder and the alternatives are fixed evidence for this comparison.
    base = scores.detach().unsqueeze(-2) - live.detach()
    local = (base + advice).log_softmax(-1).gather(
        -1, actual[..., None, None].expand(-1, -1, advice.size(2), 1)).squeeze(-1)
    ranking = -(ranks[..., :-1].log_softmax(-1) + local.detach()).logsumexp(-1)
    best = -local.amax(-1)
    # A tiny number of eligible events must not carry a whole batch.
    return ((weight * (.45 * first + .4 * ranking + .3 * best)).sum()
            + (paired * (.5 * contrast + .6 * coverage)).sum()) / scale


def candidate_counts(batch, logits, locations, kind_ids, deltas):
    """Counterfactual first types with identical decoder state and onset.

    Use the actual compact scoring locations. Only the final action residual
    changes. These diagnostic counts are never used to rank or train a slot.
    """
    indices, kinds = locations
    _, right, truth, previous, _, valid, *_ = indices
    first = right + 1
    pos = batch['loss_positions'][first] if 'loss_positions' in batch else first
    owner = pos // batch['labels'].size(1)
    group = batch['levare_group_index'].flatten()[pos] // 2 - 1
    columns = (kinds[:, None] == kind_ids).long().argmax(-1)
    original = logits.reshape(-1, logits.size(-1))[first[:, None], kinds].float()
    alternatives = original[:, None] + deltas[owner, group].index_select(-1, columns)
    change = valid.bool() & previous.ge(0) & previous.ne(truth)
    missed = change & kinds[original.argmax(-1)].ne(truth)
    choices = kinds[alternatives.argmax(-1)]
    covered = choices.eq(truth[:, None]).any(-1)
    same = choices.eq(choices[:, :1]).all(-1)
    return torch.stack((change, missed, missed & covered, missed & same)).sum(1)
