"""Event-level configuration recognition, choice and causal feedback for Levare v2."""
import torch
from torch import nn
from torch.nn import functional as F

from .group_data import (WIDTH, HISTORY, INDEX, SHAPE, DYNAMICS, RELATIONS, INTERACTIONS,
                         PARALLEL_INDEX, PARALLEL_WIDTH, PARALLEL_RELATIONS, PARALLEL_MOTION)
from .phrase_codes import nucleus
from maichart.composer_v2.motion_writing import PATHS

LATENT = 32
TRACKS = 4
CHOICES = 3
KINDS = ('tap', 'hold', 'slide', 'touch', 'touch_hold')
SHAPES = tuple('slide_' + shape for shape in PATHS)
ACTION_WIDTH = 8 + len(KINDS) + len(SHAPES)


def expand_group_weights(state, model):
    """Copy existing channels when a legacy v2 checkpoint starts a fine-tune."""
    prefix = 'levare_group.'
    expanded = dict(state)
    reference = model.levare_group.state_dict()
    # New encoder inputs and teacher inputs have zero initial influence.
    for name, old_columns in (
        ('encoder.0.weight', [*range(WIDTH-1), PARALLEL_INDEX['valid']]),
        ('motion.weight', [*range(len(SHAPE)),
                           *range(len(SHAPE)+len(PARALLEL_MOTION), reference['motion.weight'].size(1))]),
    ):
        old = state[prefix + name]
        new = old.new_zeros(reference[name].shape)
        new[:, old_columns] = old
        expanded[prefix + name] = new
    for head, first, extra in (
        ('recognize', len(SHAPE), len(PARALLEL_MOTION)),
        ('forecast', len(RELATIONS), len(PARALLEL_RELATIONS)),
        ('execute', len(RELATIONS), len(PARALLEL_RELATIONS)),
        ('read_motion', len(RELATIONS), len(PARALLEL_RELATIONS)),
    ):
        for suffix in ('weight', 'bias'):
            name = f'{head}.{suffix}'
            old = state[prefix + name]
            new = reference[name].detach().to(old).clone()
            new[:first] = old[:first]
            new[first+extra:] = old[first:]
            expanded[prefix + name] = new
    return expanded


def _step_targets(rows):
    step = rows[..., INDEX['distance']] * 4
    signed = torch.where(rows[..., INDEX['counterclockwise']] > 0, -step, step)
    known = (step > 0) | rows[..., INDEX['same_key']].bool()
    return signed.round().long().remainder(8), known


def _gather(values, index):
    return values.gather(1, index[..., None].expand(-1, -1, values.size(-1)))


def _average(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(1.e-6)


class ConfigurationGroups(nn.Module):
    """Simultaneous movement tracks and mutually exclusive continuations.

    The reader runs only over observed event rows. The demonstrator can inspect
    future groups but its codes are used only in explicitly scheduled exercises.
    """

    def __init__(self, width, *, parallel_sweeps=False):
        super().__init__()
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.progress = 0.
        self.parallel_sweeps = parallel_sweeps
        self.relations = (*RELATIONS, *PARALLEL_RELATIONS) if parallel_sweeps else RELATIONS
        self.shapes = (*SHAPE, *PARALLEL_MOTION) if parallel_sweeps else SHAPE
        self.encoder = nn.Sequential(nn.Linear(PARALLEL_WIDTH if parallel_sweeps else WIDTH, 96),
                                     nn.GELU(), nn.Linear(96, LATENT))
        self.membership = nn.Linear(LATENT, TRACKS)
        self.boundary = nn.Linear(LATENT, TRACKS)
        self.music = nn.Linear(width, LATENT)
        self.combine = nn.Sequential(nn.Linear(LATENT * (TRACKS + 3) + 1, 96),
                                     nn.GELU(), nn.Linear(96, 96), nn.GELU())
        self.propose = nn.Linear(96, CHOICES * LATENT)
        self.rank = nn.Linear(96, CHOICES + 1)
        self.recognize = nn.Linear(LATENT, len(self.shapes))
        self.interactions = nn.Linear(LATENT, len(INTERACTIONS))
        self.timing = nn.Linear(LATENT, len(DYNAMICS))
        self.forecast = nn.Linear(96, len(self.relations) + len(INTERACTIONS))
        self.motion = nn.Linear(len(self.shapes) + len(INTERACTIONS), LATENT, bias=False)
        self.teacher = nn.Sequential(nn.Linear(3 * LATENT, 64), nn.GELU(), nn.Linear(64, LATENT))
        self.execute = nn.Linear(LATENT, len(self.relations) + len(DYNAMICS))
        self.read_motion = nn.Linear(LATENT, len(self.relations) + len(INTERACTIONS))
        self.action = nn.Linear(LATENT, ACTION_WIDTH)
        self.write = nn.Linear(96 + LATENT, width, bias=False)
        nn.init.zeros_(self.write.weight)
        indices = PARALLEL_INDEX if parallel_sweeps else INDEX
        entry_fields = ('tap', 'chord', 'holding', 'tracing', 'waiting',
                        'clockwise', 'counterclockwise', 'distance', 'seconds_gap')
        if parallel_sweeps:
            entry_fields += ('pair_step_low', 'pair_step_high')
        for name, fields in [('relation_ids', self.relations), ('time_ids', DYNAMICS),
                             ('shape_ids', self.shapes),
                             ('interaction_ids', INTERACTIONS),
                             ('action_ids', KINDS + SHAPES),
                             ('entry_ids', entry_fields)]:
            self.register_buffer(name, torch.tensor([indices[f] for f in fields]), persistent=False)
        self.register_buffer('relation_outputs', torch.tensor([self.shapes.index(k) for k in self.relations]),
                             persistent=False)

    def _shape_targets(self, facts):
        return facts.index_select(-1, self.shape_ids) if self.parallel_sweeps else facts[..., :len(SHAPE)]

    def _shape_labels(self, values):
        if not self.parallel_sweeps:
            return values
        # The two signed steps are scalar input/intent features. Map them to
        # [0,1] for the shape readout without discarding counterclockwise steps.
        return torch.cat((values[..., :-2], (values[..., -2:] + 1.) * .5), -1)

    def initialize_reader(self, examples, seed):
        """Fit the new post-event reader without moving the inherited writer.

        Use CPU and a private generator, so neither the main optimizer nor
        its sampling stream depends on this bounded initialization.
        """
        import copy
        if examples is None or len(examples) < 16:
            return 0
        reader = copy.deepcopy(self).cpu()
        prefixes, examples = examples[:, :-1], examples[:, -1].contiguous()
        rng = torch.Generator().manual_seed(int(seed))
        modules = (reader.encoder, reader.recognize, reader.timing, reader.interactions,
                   reader.motion, reader.teacher, reader.action)
        parameters = [param for module in modules for param in module.parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=.003)
        targets = torch.cat((reader._shape_labels(reader._shape_targets(examples)),
                             examples.index_select(1, reader.interaction_ids)), 1).clamp(0., 1.)
        positive = ((len(examples) - targets.sum(0)) / targets.sum(0).clamp_min(1.)).clamp(1., 12.)
        for _ in range(192):
            ids = torch.randint(len(examples), (min(len(examples), 384),), generator=rng)
            rows = examples.index_select(0, ids)
            # Hide individual observations to teach redundancy between
            # directed movement, skip distance, path geometry and contacts.
            hidden = reader.encoder(rows * (torch.rand(rows.shape, generator=rng) > .15))
            logits = torch.cat((reader.recognize(hidden), reader.interactions(hidden)), 1)
            cost = F.binary_cross_entropy_with_logits(logits, targets.index_select(0, ids),
                                                      pos_weight=positive)
            cost = cost + F.smooth_l1_loss(reader.timing(hidden), rows.index_select(1, reader.time_ids))
            # Learn the translation from a movement description to a relative
            # button step and an actual token family, without absolute keys.
            demo = reader._demonstration(rows[:, None], rows.new_ones(len(rows), 1))[:, 0]
            cost = cost + reader.action_cost(demo, rows).mean()
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            optimizer.step()
        if not torch.isfinite(cost):
            raise ValueError('配置组读谱初始化出现非有限损失')
        reader._initialize_choices(prefixes, examples, rng)
        self.load_state_dict(reader.state_dict())
        return len(examples)

    def _initialize_choices(self, prefixes, examples, rng):
        """Seed distinct continuations from actual movement, then learn their prior.

        Clusters only initialize the proposals. No fixed meanings, target usage
        counts, or prototypes remain in the model. The ranker sees the prefix
        alone. Music and longer context refine both parts during normal training.
        """
        with torch.no_grad():
            keep = prefixes[:, -1, -1].bool()
            if keep.sum() < 16:
                return
            rows = examples[keep]
            motion = self._demonstration(rows[:, None], rows.new_ones(len(rows), 1))[:, 0]
            centers = motion[torch.randint(len(rows), (1,), generator=rng)]
            for _ in range(CHOICES - 1):
                d = torch.cdist(motion, centers).square().amin(1)
                if d.sum() <= 1.e-5:
                    return
                centers = torch.cat((centers, motion[torch.multinomial(d, 1, generator=rng)]))
            for _ in range(12):
                target = torch.cdist(motion, centers).argmin(1)
                means = F.one_hot(target, CHOICES).float().t()
                if means.sum(1).min() == 0:
                    return
                centers = F.normalize(means, p=1, dim=1) @ motion
            self.propose.bias.copy_(centers.clamp(-.99, .99).atanh().flatten())
            encoded, tracks, _, _ = self._read(prefixes[keep])
            bpm = prefixes[keep, -1, INDEX['tempo']].unsqueeze(-1)
            prefix = torch.cat((tracks[:, 0], encoded[:, -1], rows.new_zeros(len(rows), 2 * LATENT), bpm), -1)
        optimizer = torch.optim.AdamW([*self.combine.parameters(), *self.rank.parameters()], lr=.003)
        for _ in range(128):
            ids = torch.randint(len(rows), (min(len(rows), 384),), generator=rng)
            scores = self.rank(self.combine(prefix[ids]))[:, :CHOICES]
            cost = F.cross_entropy(scores, target[ids])
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            optimizer.step()
        if not torch.isfinite(cost):
            raise ValueError('配置组候选初始化出现非有限损失')

    def action_cost(self, code, rows):
        logits = self.action(code).float()
        step, known = _step_targets(rows)
        movement = F.cross_entropy(logits[..., :8].reshape(-1, 8), step.flatten(),
                                    reduction='none').reshape_as(step)
        labels = rows.index_select(-1, self.action_ids)
        types = F.binary_cross_entropy_with_logits(logits[..., 8:], labels, reduction='none')
        return movement * known + (types * (1. + labels * 4.)).mean(-1)

    def _action_delta(self, code, facts):
        # Map relative steps into the actual pad frame only after a single Tap.
        # Centering against an empty code removes learned frequency biases.
        moves = F.linear(code, self.action.weight).float()
        prior = facts[:, HISTORY-1:]
        pads = prior[..., INDEX['pad_1']:INDEX['pad_8']+1]
        start = pads.argmax(-1, keepdim=True)
        offsets = (torch.arange(8, device=code.device) - start).remainder(8)
        valid = (pads.sum(-1) == 1) & prior[..., INDEX['tap']].bool() & ~prior[..., INDEX['chord']].bool()
        rim = moves[..., :8].gather(-1, offsets) * valid[..., None]
        influence = self.updates.float().clamp(max=64) / 64
        return .65 * influence * torch.cat((rim, moves[..., 8:]), -1).tanh()

    def _read(self, facts):
        embedded = self.encoder(facts)
        active = self.membership(embedded).float().sigmoid() * facts[..., -1:]
        # Each slot can close independently. Products of survival probabilities
        # attenuate older observations, without making fixed beat boundaries.
        close = self.boundary(embedded).float().sigmoid()
        survival = (1 - close).unfold(1, HISTORY, 1)
        survival = F.pad(survival[..., 1:].flip(-1).cumprod(-1).flip(-1), (0, 1), value=1.)
        weight = active.unfold(1, HISTORY, 1) * survival
        history = embedded.unfold(1, HISTORY, 1).transpose(-1, -2)
        tracks = (weight.to(history.dtype) @ history) / weight.sum(-1, keepdim=True).clamp_min(1)
        return embedded, tracks.flatten(2), active, close

    def masked_recognition(self, facts, valid=None, *, breakdown=False):
        """Check a completed movement without feeding its answer bits back in."""
        labels = facts.index_select(-1, self.relation_ids).gt(.5)
        eligible = labels.any(-1) & facts[..., -1].bool()
        if valid is not None:
            eligible &= valid
        masked = facts.index_fill(-1, self.relation_ids, 0.)
        scores = self.recognize(self.encoder(masked)).index_select(-1, self.relation_outputs)
        best = scores.argmax(-1, keepdim=True)
        matches = labels.gather(-1, best).squeeze(-1)
        counts = torch.stack(((matches & eligible).sum(), eligible.sum()))
        if not breakdown:
            return counts
        # Multiple relations can coexist. Each goes into its own denominator,
        # but only the top-scoring one can count as a hit for that event.
        present = (labels & eligible[..., None]).reshape(-1, len(self.relations))
        hits = present & (best.reshape(-1, 1) == torch.arange(len(self.relations), device=facts.device))
        return torch.cat((counts, hits.sum(0), present.sum(0)))

    def validation_counts(self, batch, choices=None, *, breakdown=False):
        truth = batch['levare_group_facts'][:, HISTORY:]
        valid = batch['levare_group_weight'][:, :-1] > 0
        if 'sample_weight' in batch:
            valid &= batch['sample_weight'][:, None] > 0
        if 'mechanics_rows' in batch:
            valid &= ~batch['mechanics_rows'][:, None]
        counts = self.masked_recognition(truth, valid, breakdown=breakdown)
        if choices is None:
            return counts
        # Report greedy occupancy separately from seeded generation. Slots
        # are conditional proposals, so this is a diagnostic, not a reward.
        slots = torch.arange(CHOICES, device=valid.device)
        selected = (choices[:, :-1, None] == slots) & valid[..., None] & truth[..., -1:].bool()
        return torch.cat((counts, selected.sum((0, 1))))

    def propose_groups(self, facts, clocks, plan):
        # clocks[i] is the time of the last closed event, not the target.
        grid = plan['music_beats'].masked_fill(~plan['mask'], float('inf')).contiguous()
        offset = torch.searchsorted(grid, clocks[..., 0].contiguous(), right=True)
        right = offset.minimum(plan['mask'].sum(1, keepdim=True).sub(1).clamp_min(0))
        left = (offset - 1).clamp_min(0)
        local = _gather(plan['vectors'], left)
        upcoming = _gather(plan['vectors'], right)
        global_context = plan['global_music'].mean(1, keepdim=True)
        music = self.music(local + global_context)
        change = self.music(upcoming - local)
        encoded, tracks, active, close = self._read(facts)
        hidden = self.combine(torch.cat((tracks, encoded[:, HISTORY-1:], music, change,
                                         clocks[..., 1:]), dim=-1))
        proposals = self.propose(hidden).float().reshape(*hidden.shape[:2], CHOICES, LATENT).tanh()
        scores = self.rank(hidden).float()
        return hidden, proposals, scores, encoded, active, close, left

    def _select(self, scores, proposals, batch, anchor):
        logits = scores[..., :CHOICES]
        temperature = batch.get('intent_temperature')
        top_p = batch.get('intent_top_p')
        seed = batch.get('intent_seed')
        if temperature is not None and temperature > 0:
            logits = logits / temperature
        if top_p is not None and top_p < 1:
            valid = nucleus(logits, torch.ones_like(logits, dtype=torch.bool), top_p)
            logits = logits.masked_fill(~valid, -1.e4)
        if not self.training and seed is not None and temperature != 0:
            # Counter-based draw. Re-reading a branch never consumes random
            # numbers or increases confidence in the last decision.
            axis = torch.arange(CHOICES, device=scores.device)
            key = (anchor[..., None] * 1009 + axis * 7919 + (int(seed) % 2147483647))
            key = ((key ^ (key >> 16)) * 0x45d9f3b) & 0x7fffffff
            key = ((key ^ (key >> 16)) * 0x45d9f3b) & 0x7fffffff
            uniform = (key.float() / 2147483648.).clamp(1.e-6, 1 - 1.e-6)
            logits = logits - .4 * (-uniform.log()).log()
        best = logits.argmax(-1)
        chosen = proposals.gather(2, best[..., None, None].expand(-1, -1, 1, LATENT)).squeeze(2)
        if self.training:
            # The hard gather already sends the writing gradient to the winner.
            # The surrogate should teach the ranker only. Content in the other
            # slots still learns from the mixture and matched demonstrations.
            soft = (logits.softmax(-1)[..., None] * proposals.detach()).sum(2)
            chosen = chosen + (soft - soft.detach())
        return chosen * scores[..., -1:].sigmoid(), best

    def _demonstration(self, truth, weight):
        # Compare the motion across subdivisions without letting the clock,
        # absolute pads or chart density identify the demonstration. Relative
        # wait/trace contacts remain observable. The writer still gets time.
        interaction = truth.index_select(-1, self.interaction_ids).clamp(0., 1.)
        shape = torch.cat((self._shape_targets(truth), interaction), -1)
        current = self.motion(shape)
        following = F.pad(current[:, 1:], (0, 0, 0, 1))
        alive = (1. - self.boundary(current).float().sigmoid().mean(-1)) * (weight > 0)
        windows = F.pad(current, (0, 0, 0, HISTORY - 1)).unfold(1, HISTORY, 1)
        sustain = F.pad(alive, (0, HISTORY - 1)).unfold(1, HISTORY, 1).cumprod(-1)
        summary = (windows * sustain[:, :, None]).sum(-1) / sustain.sum(-1, keepdim=True).clamp_min(.1)
        following = following * F.pad(weight[:, 1:].gt(0), (0, 1))[..., None]
        ordered = self.teacher(torch.cat((current, following, summary), -1))
        return (ordered + summary).float().tanh()

    def _different_continuations(self, facts, proposals, reference, relation, weight):
        """Two genuinely different continuations of comparable entries.

        Match only within one chart slice. The second target supervises
        availability, never its rank for a different musical position.
        """
        entry = facts[:, HISTORY-1:-1].index_select(-1, self.entry_ids)
        valid = weight.gt(0) & facts[:, HISTORY-1:-1, -1].bool()
        other = entry.roll(1, 1)
        similar = (entry - other).abs().amax(-1) < .12
        differs = (relation - relation.roll(1, 1)).abs().amax(-1) > .5
        eligible = valid & valid.roll(1, 1) & similar & differs
        # Exclude wraparound: it may straddle padding or a chart boundary.
        eligible[:, 0] = False
        target = reference.detach()
        a = (proposals - target[:, :, None]).square().mean(-1)
        b = (proposals - target.roll(1, 1)[:, :, None]).square().mean(-1)
        # With two targets, excluding a's best slot for b or b's for a
        # suffices to find the minimum-cost one-to-one assignment.
        first, second = a.topk(2, largest=False), b.topk(2, largest=False)
        same = first.indices[..., 0] == second.indices[..., 0]
        paired = torch.minimum(first.values[..., 0] + second.values[..., 1],
                               first.values[..., 1] + second.values[..., 0])
        cost = torch.where(same, paired, first.values[..., 0] + second.values[..., 0])
        return _average(cost, weight * eligible)

    @staticmethod
    def edit_region(result, valid, anchor):
        """Mask the connected movement around an edit, even across a bar line."""
        n = valid.size(1)
        active = result['active'][:, HISTORY:HISTORY+n].detach()
        close = result['close'][:, HISTORY:HISTORY+n].detach()
        if active.size(1) != n:
            raise ValueError('配置组与待改稿事件未对齐')
        # Select the strongest participating line at this anchor. A rise in
        # closing probability ends its span, regardless of other active lines.
        row = torch.arange(len(anchor), device=valid.device)
        lane = active[row, anchor].argmax(-1)
        gather = lane[:, None, None].expand(-1, n, 1)
        affinity = active.gather(-1, gather).squeeze(2)
        stop = close.gather(-1, gather).squeeze(2)
        cuts = ((stop > .5) | (affinity < .25) | ~valid).cumsum(1)
        return (cuts == cuts[row, anchor, None]) & valid

    def _learn(self, batch, outputs, observed):
        hidden, proposals, scores, encoded, membership, close, _ = outputs
        truth = batch['levare_group_facts'][:, HISTORY:]
        weight = batch['levare_group_weight'][:, :-1] * truth[..., -1]
        if 'sample_weight' in batch:
            weight = weight * batch['sample_weight'][:, None]
        if 'mechanics_rows' in batch:
            weight = weight * ~batch['mechanics_rows'][:, None]
        relation = truth.index_select(-1, self.relation_ids)
        time = truth.index_select(-1, self.time_ids)
        interaction = truth.index_select(-1, self.interaction_ids).clamp(0., 1.)
        current = encoded[:, HISTORY:]

        def binary(logits, target):
            error = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
            return (error * (1. + 4. * target)).mean(-1)

        def distance(predicted, target):
            return F.smooth_l1_loss(predicted.float(), target.float(), reduction='none').mean(-1)

        # Explicit recognition and continuation probes. No predicted hand is
        # promoted to an observed label. Common membership is permutation free.
        shape = binary(self.recognize(current), self._shape_labels(self._shape_targets(truth)).clamp(0., 1.))
        recognition = shape + distance(self.timing(current), time)
        previous = membership[:, HISTORY-1:-1]
        shared = previous * membership[:, HISTORY:] * (1.-close[:, HISTORY:])
        link = 1. - (1.-shared).prod(-1)
        connected = (relation[..., :4].amax(-1) > 0) | (interaction[..., :3].amax(-1) > 0)
        overlap = interaction[..., :3].amax(-1)
        if self.parallel_sweeps:
            paired = relation[..., len(RELATIONS):].amax(-1)
            connected |= paired.bool()
            overlap = torch.maximum(overlap, paired)
        separated = (truth[..., INDEX['gap_change']] > .65) & ~connected
        edge_weight = weight * (connected | separated) * batch['levare_group_facts'][:, HISTORY-1:-1, -1]
        continuity = _average((link - connected.float()).square(), edge_weight)
        # A trajectory can intersect a concurrent tap chain. Supervise the
        # union of memberships, not an absolute hand or a named style.
        count = membership[:, HISTORY:].sum(-1)
        occupancy = _average((count - 1. - overlap).square(), weight)
        recognition = _average(recognition, weight) + continuity + .1 * occupancy

        forecast = self.forecast(hidden[:, :-1])
        future_moves, future_contact = forecast.split([len(self.relations), len(INTERACTIONS)], -1)
        recognition = recognition + _average(binary(future_moves, relation), weight)
        contact_weight = weight * (1 + 3 * interaction.amax(-1))
        contact = _average(binary(self.interactions(current), interaction)
                           + binary(future_contact, interaction), contact_weight)

        reference = self._demonstration(truth, weight)
        signatures = torch.cat((relation, interaction), -1)
        recognition = recognition + _average(binary(self.read_motion(reference), signatures), weight)
        # Cross-event contrast keeps similar directions close across tempi.
        # A stationary teacher that maps every phrase to the same vector
        # cannot satisfy these order and contact constraints.
        distinct = (signatures - signatures.roll(1, 1)).abs().amax(-1)
        paired = weight * distinct * weight.roll(1, 1).gt(0)
        separation = (reference - reference.roll(1, 1)).square().mean(-1)
        recognition = recognition + _average(F.relu(.12 - separation), paired)
        goal = torch.cat((relation, time), -1)
        prediction = self.execute(reference)
        actual = self.execute(observed[:, :-1])
        alternative = prediction.detach().roll(1, 1)
        # A pair is informative only if its observable motion differs.
        fit = distance(prediction, goal)
        margin = F.relu(.025 + fit - distance(alternative.detach(), goal))
        execution = _average(fit + distance(actual, goal), weight) + _average(margin, paired)
        reference_cost = self.action_cost(reference, truth)
        wrong_cost = self.action_cost(reference.roll(1, 1).detach(), truth)
        execution = execution + _average(reference_cost, weight)
        execution = execution + _average(F.relu(.1 + reference_cost - wrong_cost.detach()), paired)
        # Multiple hypotheses compete by how well they explain the reference.
        # There is no reward for frequency or for reselecting one's own idea.
        error = (proposals[:, :-1] - reference.detach()[:, :, None]).square().mean(-1)
        mixture = scores[:, :-1, :CHOICES].log_softmax(-1) - error / .08
        # Score reference utility against the same readout with no code.
        neutral = self.execute.bias.detach().float().expand_as(goal)
        use = (distance(neutral, goal) - fit.detach()).clamp(0., .05) * 20
        gate = F.binary_cross_entropy_with_logits(scores[:, :-1, -1], use, reduction='none')
        selection = _average(-mixture.logsumexp(-1) + gate, weight)
        selection = selection + self._different_continuations(
            batch['levare_group_facts'], proposals[:, :-1], reference, relation, weight)
        loss = .05 * recognition + .05 * selection + .03 * execution + .05 * contact
        metrics = dict(levare_group_mass=weight.sum().detach(), levare_group_loss=loss,
                       levare_recognition_loss=recognition.detach(),
                       levare_selection_group_loss=selection.detach(),
                       levare_interaction_loss=contact.detach(), levare_execution_loss=execution.detach())
        return reference, metrics

    def forward(self, batch, plan, *, learn=False):
        outputs = self.propose_groups(batch['levare_group_facts'], batch['levare_group_clock'], plan)
        hidden, proposals, scores, _, active, close, anchor = outputs
        chosen, indices = self._select(scores, proposals, batch, anchor)
        metrics = {}
        causal = chosen
        if learn and chosen.size(1) > 1:
            reference, metrics = self._learn(batch, outputs, chosen)
            probability = .5 * max(0., 1. - self.progress / .6)
            if self.training and probability > 0:
                guide = torch.rand_like(reference[..., 0]) < probability
                guide &= batch['levare_group_weight'][:, :-1] > 0
                guided = torch.where(guide[..., None], reference, chosen[:, :-1])
                chosen = torch.cat((guided, chosen[:, -1:]), dim=1)
        if 'levare_group_override' in batch:
            chosen = batch['levare_group_override'].expand_as(chosen)
        def project(code):
            delta = self.write(torch.cat((hidden, code), -1)).tanh() * .35
            actions = self._action_delta(code, batch['levare_group_facts'])
            return torch.cat((delta, actions.to(delta.dtype)), -1)
        delta = project(chosen)
        auxiliary = delta if causal is chosen else project(causal)
        return dict(delta=delta, causal=auxiliary, metrics=metrics, choice=indices,
                    confidence=scores[..., -1].sigmoid(), active=active, close=close)
