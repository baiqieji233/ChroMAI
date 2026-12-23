"""Event-level configuration recognition, choice and causal feedback for Levare v2."""
import torch
from torch import nn
from torch.nn import functional as F

from .group_data import (WIDTH, HISTORY, LANDING_WIDTH, INDEX, SHAPE, DYNAMICS, RELATIONS, INTERACTIONS,
                         PARALLEL_INDEX, PARALLEL_WIDTH, PARALLEL_RELATIONS, PARALLEL_MOTION, STARTS)
from .phrase_codes import nucleus
from .family import demonstration_probability
from .author_context import WIDTH as AUTHOR_WIDTH, PATTERNS, STROKES, LIVE, COUNTS
from .sections import PROFILE
from maichart.composer_v2.motion_writing import PATHS, SHAPES as ROUTE_SYMBOLS

LATENT = 32
TRACKS = 4
CHOICES = 3
ACTION_GAIN = .65
KINDS = ('tap', 'hold', 'slide', 'touch', 'touch_hold')
SHAPES = tuple('slide_' + shape for shape in PATHS)
ACTION_WIDTH = 8 + len(KINDS) + len(SHAPES)
WRITER_WIDTH = 8 + 2 * len(KINDS) + len(ROUTE_SYMBOLS)
AUTHOR_MODULES = ('author', 'pair_action', 'pair_motion', 'pair_read', 'masked_transition',
                  'arrival', 'motion_hint', 'stroke_response', 'write_action', 'start_hint', 'start_response',
                  'start_prior', 'start_clock')
START_HISTORY = ('same_key', 'turn_back', 'ring_continuation', 'seconds_gap', 'gap_change',
                 'chord', 'tap', 'hold', 'slide', 'touch', 'waiting', 'holding', 'tracing',
                 'release', 'overlap', 'distance', 'skip_distance', 'same_start', 'valid')


def writer_columns(codec, components):
    """Map an actual decision to its own residual. The last column is zero.

    Saying a Tap occurs somewhere in a chord does not tell us its first
    note, or whether to add a second one. Route symbols remain distinct,
    including < vs >, and can only be suggested at a grammar predecessor.
    """
    next_shape = set()
    for pattern in codec.templates:
        for left, right in zip(pattern, pattern[1:]):
            if right.startswith('S:') and right[2:] in ROUTE_SYMBOLS:
                next_shape.add((left, right))
    kinds = {'N:' + name: 8+i for i, name in enumerate(KINDS)}
    paths = {'S:' + name: 8+2*len(KINDS)+i for i, name in enumerate(ROUTE_SYMBOLS)}
    def address(previous, token):
        if previous == 'N:tap' and token.startswith('P:'):
            return int(token[2:]) - 1
        if token in kinds:
            if previous.startswith('F:'):
                return kinds[token]
            if previous == '[END_NOTE]':
                return kinds[token] + len(KINDS)
        if token in paths:
            if previous.startswith('P:') and previous[2:].isdigit():
                previous = '<button>'
            elif previous == '[END_DURATION]':
                previous = '<duration>'
            if (previous, token) in next_shape:
                return paths[token]
        return WRITER_WIDTH
    return torch.tensor([[address(previous, codec.tokens[index]) for index in components]
                         for previous in codec.tokens], dtype=torch.long)


def group_policy(config):
    if config.get('levare_preparation'):
        return 'configuration_groups_v4'
    if config.get('levare_author_context'):
        return 'configuration_groups_v3'
    return 'configuration_groups_v2' if config.get('levare_parallel_sweeps') else 'configuration_groups_v1'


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


def start_ranks(predictions, starts, weights):
    """Within-slice rank of each real opening among non-openings of its kind.

    Each opening gets one vote. Ties get half, unknowns and rows without a
    contrast get none. Sorting avoids a quadratic table of position pairs.
    """
    known = weights[..., None] > 0
    positive = (starts > 0) & known
    negative = starts.eq(0) & known
    choices = predictions.transpose(-1, -2).contiguous().float()
    other = choices.masked_fill(~negative.transpose(1, 2), torch.inf).sort(-1).values
    left = torch.searchsorted(other, choices)
    right = torch.searchsorted(other, choices, right=True)
    counts = negative.sum(1)
    vote = positive.transpose(1, 2) & counts[..., None].gt(0)
    ranks = (.5 * (left + right) / counts[..., None].clamp_min(1)) * vote
    return torch.cat((ranks.sum((1, 3)), vote.sum((0, 2))[None]), 0)


class ConfigurationGroups(nn.Module):
    """Simultaneous movement tracks and mutually exclusive continuations.

    The reader runs only over observed event rows. The demonstrator can inspect
    future groups but its codes are used only in explicitly scheduled exercises.
    """

    def __init__(self, width, *, parallel_sweeps=False, author_context=False, preparation=False,
                 reprise=False, phrasing=False, motion_reprise=False, interval=False, response=False, partner=False,
                 alignment=False):
        super().__init__()
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.progress = 0.
        self.demonstrations = True
        self.parallel_sweeps = parallel_sweeps
        self.author_context = author_context
        if reprise:
            from .reprise import Reprise
            self.reprise = Reprise()
        if motion_reprise:
            if not reprise:
                raise ValueError('相对走向需要先启用乐句呼应')
            from .relative_motion import MotionReprise
            self.motion_reprise = MotionReprise()
        if phrasing:
            from .phrasing import Phrasing
            with torch.random.fork_rng(devices=[]):
                self.phrasing = Phrasing(width, 96, LATENT)
        if interval:
            if not phrasing:
                raise ValueError('落音间隔预判需要采音与动作衔接')
            from .intervals import IntervalForecast
            with torch.random.fork_rng(devices=[]):
                self.interval = IntervalForecast()
        if response or interval and reprise:
            if not reprise:
                raise ValueError('节奏与时长呼应需要先启用乐句呼应')
            from .responses import TemporalResponse
            self.response = TemporalResponse()
        if partner:
            if not motion_reprise or not hasattr(self, 'response'):
                raise ValueError('双押配对需要相对走向和节奏呼应')
            from .partners import PairReprise
            self.partner = PairReprise()
        if alignment:
            if not partner:
                raise ValueError('整组走向需要启用双押配对')
            from .relative_motion import SequenceReprise
            self.alignment = SequenceReprise()
        if preparation:
            from .preparation import Preparation
            with torch.random.fork_rng(devices=[]):
                self.preparation = Preparation(32, 96, LATENT, width)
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
        if author_context:
            # Adding optional probes must not change the inherited RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.author = nn.Linear(AUTHOR_WIDTH + LATENT + 2 * len(PROFILE) + len(STARTS), 96, bias=False)
                # Four separations, with no hand identities or named codes.
                self.pair_action = nn.Linear(LATENT, 4 * 8, bias=False)
                self.pair_motion = nn.Sequential(nn.Linear(29, LATENT, bias=False), nn.GELU())
                self.pair_read = nn.Linear(LATENT, len(PARALLEL_RELATIONS))
                self.masked_transition = nn.Sequential(nn.Linear(4 * (LATENT + 34), 96), nn.GELU(),
                    nn.Linear(96, len(RELATIONS) + len(PATTERNS)))
                self.arrival = nn.Linear(96 + LATENT + 5 + len(STARTS), CHOICES + 1, bias=False)
                self.motion_hint = nn.Linear(len(STROKES), LATENT, bias=False)
                self.stroke_response = nn.Linear(LATENT, len(STROKES)+2)
                # The balanced multi-label recognition scores are not token
                # probabilities. Learn a separate, initially neutral correction
                # exclusively from the loss on actual writing decisions.
                self.write_action = nn.Linear(LATENT, WRITER_WIDTH, bias=False)
                self.start_hint = nn.Linear(len(STARTS), LATENT, bias=False)
                self.start_response = nn.Linear(LATENT, len(STARTS), bias=False)
                self.start_prior = nn.Linear(len(START_HISTORY) + len(STROKES) + 10, len(STARTS))
                self.start_clock = nn.Linear(9, len(STARTS), bias=False)
            self.register_buffer('prior_ids', torch.tensor([PARALLEL_INDEX[k] for k in START_HISTORY]),
                                 persistent=False)
            nn.init.zeros_(self.start_response.weight)
            nn.init.zeros_(self.start_prior.weight)
            nn.init.constant_(self.start_prior.bias, -1.5)
            nn.init.zeros_(self.start_clock.weight)
            nn.init.zeros_(self.write_action.weight)
            nn.init.zeros_(self.author.weight)
            nn.init.zeros_(self.pair_action.weight)
            nn.init.zeros_(self.masked_transition[-1].weight)
            nn.init.zeros_(self.masked_transition[-1].bias)
            nn.init.zeros_(self.arrival.weight)
            self.register_buffer('witness_ids', torch.tensor([
                INDEX['tap'], INDEX['clockwise'], INDEX['counterclockwise'], INDEX['distance'],
                INDEX['skip_distance'], INDEX['seconds_gap'], INDEX['gap_change'], INDEX['beat_gap'],
                PARALLEL_INDEX['valid'], PARALLEL_INDEX['pair_step_low'],
                PARALLEL_INDEX['pair_step_high']]), persistent=False)
            self.register_buffer('step_axis', torch.arange(5), persistent=False)
            self.register_buffer('trace_axis', torch.arange(25), persistent=False)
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
        if self.author_context:
            examples = examples[..., :PARALLEL_WIDTH]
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

    def _start_features(self, previous, authored):
        # Neither the absolute number of a pad nor the song/section identity
        # is needed to learn when a fresh motion can begin.
        live = 3 * len(COUNTS)
        phase = previous[..., INDEX['beat_phase']:INDEX['beat_phase']+1] * (2 * torch.pi)
        return torch.cat((previous.index_select(-1, self.prior_ids), authored[..., -len(STROKES):],
                          authored[..., live:live+6], authored[..., live+len(LIVE):live+len(LIVE)+2],
                          phase.sin(), phase.cos()), -1)

    @staticmethod
    def _start_timing(phase, known):
        angle = phase * (2 * torch.pi)
        return torch.cat((known, angle.cos(), angle.sin(), (2*angle).cos(), (2*angle).sin()), -1)

    def _initialize_starts(self, examples, starts, rng):
        # Only the approved real examples are used here, never the artificial
        # geometry exercise. No recorded hand, target pad or future gap.
        prev, here = examples[:, -2], examples[:, -1]
        history = self._start_features(prev, prev[:, PARALLEL_WIDTH:])
        stamp = self._start_timing(here[:, INDEX['beat_phase']:INDEX['beat_phase']+1],
            here[:, [INDEX[k] for k in ('seconds_gap','tempo','holding','waiting','tracing')]])
        parameters = [*self.start_prior.parameters(), *self.start_clock.parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=.025, weight_decay=.15)
        for _ in range(144):
            row = torch.randint(len(starts), (min(len(starts), 512),), generator=rng)
            goal = starts[row].clamp_min(0).float()
            known = (starts[row] >= 0) * (1. + 4. * goal)
            before = self.start_prior(history[row])
            after = before + self.start_clock(stamp[row])
            loss = .5 * sum(F.binary_cross_entropy_with_logits(x, goal, weight=known)
                            for x in (before, after))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError('配置起手初始化出现非有限损失')

    def initialize_transitions(self, examples, seed, *, starts=None):
        """Fit only the new hidden-label check, including on old v2 upgrades.

        The deployed movement reader, planner and writer keep their parameters.
        Reuse the same small approved sample, before any optimization step.
        """
        if examples is None or len(examples) < 16:
            return 0
        import copy
        from .group_data import contact_exercises
        reader = copy.deepcopy(self).cpu()
        with torch.no_grad():
            sample = torch.cat((examples[:, -4:], contact_exercises()))
            rows = sample[..., :PARALLEL_WIDTH]
            inputs, base, traces = reader._masked_inputs(rows, last_only=True)
            stroke = sample[:, -1, -len(STROKES):]
            labels = torch.cat((rows[:, -1].index_select(-1, reader.relation_ids), stroke[:, :len(PATTERNS)]), -1)
            count = labels.sum(0)
            positive = ((len(labels)-count) / count.clamp_min(1.)).pow(.25).clamp(1., 8.)
        rng = torch.Generator().manual_seed(int(seed))
        names = ('masked_transition', 'pair_motion', 'pair_read')
        parameters = [p for name in names for p in reader.get_submodule(name).parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=.004)
        for _ in range(512):
            indices = torch.randint(len(rows), (min(len(rows), 512),), generator=rng)
            score = reader._transition_scores(inputs[indices], base[indices], traces[indices])
            target = labels[indices]
            cost = F.binary_cross_entropy_with_logits(score, target, pos_weight=positive)
            cost = cost + .25 * reader._shape_competition(score, target).mean()
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            optimizer.step()
        if not torch.isfinite(cost):
            raise ValueError('配置关系辨认初始化出现非有限损失')
        if starts is not None:
            reader._initialize_starts(examples, starts, rng)
            names += ('start_prior', 'start_clock')
        for name in names:
            self.get_submodule(name).load_state_dict(reader.get_submodule(name).state_dict())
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

    def _pair_logits(self, code, previous):
        """Rotate the unordered response back into the original pad frame.

        Choose the start of the shorter arc as origin. Opposite pads admit
        both origins, so neither spelling nor a 180 degree rotation can give
        one hand priority. Leave the final choice to the normal writer.
        """
        pads = previous[..., INDEX['pad_1']:INDEX['pad_8']+1]
        lo = pads.argmax(-1)
        hi = 7 - pads.flip(-1).argmax(-1)
        gap = hi - lo
        start = torch.where(gap > 4, hi, lo)
        separation = (4 - (gap - 4).abs()).clamp(1, 4)
        relative = (torch.arange(8, device=pads.device) - start[..., None]).remainder(8)
        index = (separation[..., None] - 1) * 8 + relative
        logits = self.pair_action(code).float().gather(-1, index)
        return torch.where(gap[..., None] == 4, .5 * (logits + logits.roll(4, -1)), logits)

    def _action_delta(self, code, facts):
        # Map relative steps into the actual pad frame only after a single Tap.
        # Centering against an empty code removes learned frequency biases.
        moves = (self.write_action(code) if self.author_context else F.linear(code, self.action.weight)).float()
        prior = facts[:, HISTORY-1:]
        pads = prior[..., INDEX['pad_1']:INDEX['pad_8']+1]
        start = pads.argmax(-1, keepdim=True)
        offsets = (torch.arange(8, device=code.device) - start).remainder(8)
        valid = (pads.sum(-1) == 1) & prior[..., INDEX['tap']].bool() & ~prior[..., INDEX['chord']].bool()
        rim = moves[..., :8].gather(-1, offsets) * valid[..., None]
        if self.author_context:
            double = ((pads.sum(-1) == 2) & prior[..., INDEX['tap']].bool() &
                      (prior[..., INDEX['hold']:INDEX['chord']].amax(-1) == 0))
            pair = self._pair_logits(code, prior)
            rim = rim + (pair - pair.mean(-1, keepdim=True)) * double[..., None]
            # Both new write paths start at zero. The old warmup scaled a
            # pretrained classifier; applying it here would block step one.
            return F.pad(ACTION_GAIN * torch.cat((rim, moves[..., 8:]), -1).tanh(), (0, 1))
        influence = self.updates.float().clamp(max=64) / 64
        return ACTION_GAIN * influence * torch.cat((rim, moves[..., 8:]), -1).tanh()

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

    def _pair_traces(self, facts):
        # Two successive signed displacements on each physical line. Pool
        # AFTER linking each line, so reversing, converging and spreading
        # cannot alias. Nothing here depends on chord order or absolute hand.
        first = PARALLEL_INDEX['pair_step_low']
        current = facts[..., first:first+2] * 2 + 2
        prior = F.pad(current[..., :-1, :], (0, 0, 1, 0), value=2.)
        code = prior * 5 + current
        pooled = code[..., None].eq(self.trace_axis).float().sum(-2)
        active = current.ne(2).any(-1, keepdim=True) & prior.ne(2).any(-1, keepdim=True)
        # The rate of change of the gap between the two pads distinguishes
        # moving together from approaching/receding. This quantity survives
        # both rotation and swapping the two histories.
        relative = torch.stack(((current[..., 0]-current[..., 1]).abs(),
                                (prior[..., 0]-prior[..., 1]).abs(),
                                (current-prior).abs().sum(-1), facts[..., INDEX['gap_change']] * 4), -1)
        return torch.cat((pooled, relative), -1) * active

    def _masked_inputs(self, facts, *, last_only=False):
        masked = facts.index_fill(-1, self.relation_ids, 0.)
        embedded = self.encoder(masked)
        raw = masked.index_select(-1, self.witness_ids)
        count = masked[..., INDEX['pad_1']:INDEX['pad_8']+1].sum(-1, keepdim=True)
        # Relative geometry survives chart rotation. Neither a pad number
        # nor a song's average density should identify a named movement.
        # Keep one button of displacement visible even if the older encoder
        # has large activations. No song-level statistics enter these units.
        geometry = torch.cat((raw[..., :3], raw[..., 3:5]*4, raw[..., 5:9],
                              raw[..., 9:]*3, count, raw[..., -2:].abs()*3), -1)
        # Button displacements are discrete. A single unit of pitch is not
        # half a skip or halfway between a repeated button and a two-pad jump.
        steps = torch.cat((raw[..., 3:5] * 4, raw[..., -2:] * 2 + 2), -1)
        discrete = steps[..., None].eq(self.step_axis).flatten(-2)
        frames = torch.cat((.125 * F.layer_norm(embedded, (LATENT,)), geometry, discrete), -1)
        if last_only:
            frames, embedded = frames.flatten(-2), embedded[..., -1, :]
        else:
            frames = F.pad(frames, (0, 0, 3, 0)).unfold(-2, 4, 1).transpose(-1,-2).flatten(-2)
        scores = self.recognize(embedded).index_select(-1, self.relation_outputs)
        traces = self._pair_traces(masked)
        return (frames, F.pad(scores[..., :len(RELATIONS)], (0, len(PATTERNS))),
                traces[..., -1, :] if last_only else traces)

    def _transition_scores(self, frames, base, traces):
        read = base + self.masked_transition(frames)
        pairs = self.pair_read(self.pair_motion(traces))
        return torch.cat((read[..., :len(RELATIONS)], pairs, read[..., len(RELATIONS):]), -1)

    @property
    def review_relations(self):
        return (*self.relations, *PATTERNS) if self.author_context else self.relations

    def _masked_scores(self, facts):
        if not self.author_context:
            masked = facts.index_fill(-1, self.relation_ids, 0.)
            return self.recognize(self.encoder(masked)).index_select(-1, self.relation_outputs)
        return self._transition_scores(*self._masked_inputs(facts))

    def _shape_competition(self, scores, labels):
        # Only geometric subtypes of one frame compete. A moving chord can
        # still be a chord, and sweeping and tapping are never forced apart.
        def group(logits, target):
            scores = F.pad(logits.float(), (1, 0))
            chosen = (logits * target).sum(-1)
            return scores.logsumexp(-1) - chosen
        pair = slice(len(RELATIONS), len(self.relations))
        return group(scores[..., pair], labels[..., pair]) + group(scores[..., -3:], labels[..., -3:])

    @staticmethod
    def _subtype_odds(logits):
        # Train and report a mutually exclusive subtype against all others,
        # including the null option. Do not pick a subtype if none is clear.
        matrix = logits[..., None, :].expand(*logits.shape, logits.size(-1))
        other = matrix.masked_fill(torch.eye(logits.size(-1), dtype=torch.bool, device=logits.device), -torch.inf)
        return logits - F.pad(other, (1, 0)).logsumexp(-1)

    def masked_recognition(self, facts, valid=None, *, breakdown=False, history=None, multilabel=False, strokes=None):
        """Check a completed movement without feeding its answer bits back in."""
        labels = facts.index_select(-1, self.relation_ids).gt(.5)
        if strokes is not None:
            labels = torch.cat((labels, strokes[..., :len(PATTERNS)] > .5), -1)
        evaluated = facts[..., -1].bool()
        if valid is not None:
            evaluated &= valid
        eligible = labels.any(-1) & evaluated
        scores = (self._masked_scores(facts) if history is None else
                  self._masked_scores(torch.cat((history, facts), -2))[..., history.size(-2):, :])
        scores = scores[..., :labels.size(-1)]
        if self.author_context:
            scores = scores.clone()
            pair = slice(len(RELATIONS), len(self.relations))
            scores[..., pair] = self._subtype_odds(scores[..., pair])
            if strokes is not None:
                scores[..., -3:] = self._subtype_odds(scores[..., -3:])
        best = scores.argmax(-1, keepdim=True)
        matches = labels.gather(-1, best).squeeze(-1)
        counts = torch.stack(((matches & eligible).sum(), eligible.sum()))
        if not breakdown:
            return counts
        # Multiple relations can coexist. Each goes into its own denominator,
        # but only the top-scoring one can count as a hit for that event.
        present = (labels & eligible[..., None]).reshape(-1, labels.size(-1))
        hits = present & (best.reshape(-1, 1) == torch.arange(labels.size(-1), device=facts.device))
        detail = torch.cat((counts, hits.sum(0), present.sum(0)))
        if multilabel:
            calls = ((scores > 0) & evaluated[..., None]).reshape_as(present)
            detail = torch.cat((detail, (calls & present).sum(0), calls.sum(0)))
        return detail

    def validation_counts(self, batch, choices=None, *, breakdown=False, multilabel=False):
        truth = batch['levare_group_facts'][:, HISTORY:]
        valid = batch['levare_group_weight'][:, :-1] > 0
        if 'sample_weight' in batch:
            valid &= batch['sample_weight'][:, None] > 0
        if 'mechanics_rows' in batch:
            valid &= ~batch['mechanics_rows'][:, None]
        history = batch['levare_group_facts'][:, HISTORY-3:HISTORY] if self.author_context else None
        strokes = batch['levare_author'][:, 1:, -len(STROKES):] if self.author_context else None
        counts = self.masked_recognition(truth, valid, breakdown=breakdown,
                                         history=history, multilabel=multilabel, strokes=strokes)
        if choices is None:
            return counts
        # Report greedy occupancy separately from seeded generation. Slots
        # are conditional proposals, so this is a diagnostic, not a reward.
        slots = torch.arange(CHOICES, device=valid.device)
        selected = (choices[:, :-1, None] == slots) & valid[..., None] & truth[..., -1:].bool()
        return torch.cat((counts, selected.sum((0, 1))))

    def propose_groups(self, facts, clocks, plan, authored=None, musical_guide=None):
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
        opening = None
        if self.author_context:
            # Compare the completed prefix with a music-only forecast, never
            # the human target or a previously sampled plan. In particular a
            # new idea is allowed to depart from an earlier refrain.
            profile = _gather(plan['section_profile'].detach(), left)
            upcoming_change = _gather(plan['next_section_change'], left)
            paired = self.pair_motion(self._pair_traces(facts[:, HISTORY-2:])[:, 1:])
            opening = self.start_prior(self._start_features(facts[:, HISTORY-1:], authored)).float()
            # The estimate is a cue, not another observation. Only human
            # movement starts can train it. Do not write it to the journal.
            context = torch.cat((authored, paired, profile - authored[..., :len(PROFILE)], upcoming_change,
                                 opening.detach().sigmoid()), -1)
            hidden = hidden + .5 * self.author(context).tanh()
        preference = direct = None
        if hasattr(self, 'preparation'):
            guide, preference, direct = self.preparation.read(plan, clocks[..., 0])
            hidden = hidden + .35 * guide
        if musical_guide is not None:
            hidden = hidden + musical_guide.to(hidden.dtype)
        proposals = self.propose(hidden).float().reshape(*hidden.shape[:2], CHOICES, LATENT).tanh()
        scores = self.rank(hidden).float()
        return hidden, proposals, scores, encoded, active, close, left, opening, preference, direct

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

    def _demonstration(self, truth, weight, strokes=None, starts=None):
        # Compare the motion across subdivisions without letting the clock,
        # absolute pads or chart density identify the demonstration. Relative
        # wait/trace contacts remain observable. The writer still gets time.
        interaction = truth.index_select(-1, self.interaction_ids).clamp(0., 1.)
        shape = torch.cat((self._shape_targets(truth), interaction), -1)
        current = self.motion(shape)
        if strokes is not None:
            current = current + self.motion_hint(strokes)
        following = F.pad(current[:, 1:], (0, 0, 0, 1))
        alive = (1. - self.boundary(current).float().sigmoid().mean(-1)) * (weight > 0)
        windows = F.pad(current, (0, 0, 0, HISTORY - 1)).unfold(1, HISTORY, 1)
        sustain = F.pad(alive, (0, HISTORY - 1)).unfold(1, HISTORY, 1).cumprod(-1)
        summary = (windows * sustain[:, :, None]).sum(-1) / sustain.sum(-1, keepdim=True).clamp_min(.1)
        following = following * F.pad(weight[:, 1:].gt(0), (0, 1))[..., None]
        ordered = self.teacher(torch.cat((current, following, summary), -1))
        if starts is not None:
            # A short slice can end on the opening Tap. Preserve the gist
            # of its witnessed continuation without passing any future pad,
            # clock or hand to the causal planner.
            ordered = ordered + self.start_hint(starts.clamp_min(0).float())
        return (ordered + summary).float().tanh()

    def _start_cost(self, reference, proposals, scores, arrived, starts, weight, opening, adjustment):
        """Learn likely beginnings from music and history, not a slot ID.

        Compare all proposals to the human continuation. Marginalize the
        unobserved choice, including when two proposals are equally good.
        Never use the model's chosen gesture as anyone's training label.
        """
        valid = starts.ge(0)
        target = starts.clamp_min(0).float()
        # Separate a shared rhythm/history estimate from what each proposed
        # realization adds. Once timing is known the prior may change; no
        # proposal can supply evidence for its own correctness.
        base = torch.stack((opening, opening + adjustment))[:, :, :-1]
        ranks = torch.stack((scores, arrived))[:, :, :-1, :CHOICES]
        correction = self.start_response(torch.cat((reference.unsqueeze(2), proposals[:, :-1]), 2)).float()
        logits = base.unsqueeze(-2) + correction
        error = F.binary_cross_entropy_with_logits(logits, target[:, :, None].expand_as(logits),
                                                   reduction='none')
        mass = (1. + 4. * target) * valid
        cost = (error * mass[:, :, None]).sum(-1) / valid.sum(-1, keepdim=True).clamp_min(1)
        choice = -(ranks.log_softmax(-1) - cost[..., 1:]).logsumexp(-1)
        report = None
        if not self.training:
            # Only scores computed from the prefix, audio and (for the second
            # reading) actual time. The demonstration is column zero, omitted.
            expected = (ranks.softmax(-1)[..., None] * logits[..., 1:, :].sigmoid()).sum(-2)
            report = start_ranks(torch.cat((expected, base.sigmoid())), starts, weight)
        return _average((choice + cost[..., 0]).mean(0), weight * valid.any(-1)), report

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

    def _learn(self, batch, outputs, observed, arrived=None, adjustment=None):
        hidden, proposals, scores, encoded, membership, close, _, opening, preference, _ = outputs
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
        # A pass through a contact or across a star head gives a connection.
        # Merely tapping while a different hand is occupied gives concurrency,
        # not proof that the two successive taps belong to one movement.
        overlap = interaction[..., :3].amax(-1)
        connected = (relation[..., :4].amax(-1) > 0) | (interaction[..., 2:].amax(-1) > 0)
        overlap = torch.maximum(overlap, truth[..., INDEX['holding']].clamp(0, 1))
        if self.parallel_sweeps:
            paired = relation[..., len(RELATIONS):].amax(-1)
            connected |= paired.bool()
            overlap = torch.maximum(overlap, paired)
        separated = (truth[..., INDEX['gap_change']] > .65) & ~connected & (overlap == 0)
        edge_weight = weight * (connected | separated) * batch['levare_group_facts'][:, HISTORY-1:-1, -1]
        continuity = _average((link - connected.float()).square(), edge_weight)
        # A trajectory can intersect a concurrent tap chain. Supervise the
        # union of memberships, not an absolute hand or a named style.
        count = membership[:, HISTORY:].sum(-1)
        occupancy = _average((count - 1. - overlap).square(), weight)
        recognition = _average(recognition, weight) + continuity + .1 * occupancy
        strokes = None
        if self.author_context:
            # Include the three preceding contacts, so ABAB and ABCB are
            # identifiable without reading the result bits being tested.
            strokes = batch['levare_author'][:, 1:, -len(STROKES):]
            masked = self._masked_scores(batch['levare_group_facts'][:, HISTORY-3:])[:, 3:]
            labels = torch.cat((relation, strokes[..., :len(PATTERNS)]), -1)
            recognition = recognition + _average(binary(masked, labels)
                                                  + .1 * self._shape_competition(masked, labels), weight)

        forecast = self.forecast(hidden[:, :-1])
        future_moves, future_contact = forecast.split([len(self.relations), len(INTERACTIONS)], -1)
        recognition = recognition + _average(binary(future_moves, relation), weight)
        contact_weight = weight * (1 + 3 * interaction.amax(-1))
        contact = _average(binary(self.interactions(current), interaction)
                           + binary(future_contact, interaction), contact_weight)

        starts = batch.get('levare_starts') if self.author_context else None
        reference = self._demonstration(truth, weight, strokes, starts)
        signatures = torch.cat((relation, interaction), -1)
        recognition = recognition + _average(binary(self.read_motion(reference), signatures), weight)
        if strokes is not None:
            # A single code can support a sweep AND individual strikes. The
            # choice of hand has a separate abstention target from complete
            # hand paths and cannot be inferred from a mere row of pads.
            read = self.stroke_response(reference).float()
            actual_stroke = self.stroke_response(observed[:, :-1]).float()
            perception = binary(read[..., :-2], strokes) + binary(actual_stroke[..., :-2], strokes)
            recognition = recognition + .5 * _average(perception, weight)
            signatures = torch.cat((signatures, strokes[..., :len(PATTERNS)]), -1)
            links = batch.get('levare_gesture_hands')
            if links is not None:
                same, known, available = links.unbind(-1)
                linkage = F.binary_cross_entropy_with_logits(actual_stroke[..., -2], same, reduction='none')
                abstention = F.binary_cross_entropy_with_logits(actual_stroke[..., -1], known, reduction='none')
                recognition = recognition + .2 * _average(linkage * known + abstention, weight * available)
        # Cross-event contrast keeps similar directions close across tempi.
        # A stationary teacher that maps every phrase to the same vector
        # cannot satisfy these order and contact constraints.
        distinct = (signatures - signatures.roll(1, 1)).abs().amax(-1)
        paired = weight * distinct * weight.roll(1, 1).gt(0)
        paired[:, 0] = 0.  # The first target never follows the last one.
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
        if self.author_context:
            previous_rows = batch['levare_group_facts'][:, HISTORY-1:-1]
            pair_column = PARALLEL_INDEX['pair_step_low']
            moving_pair = truth[..., pair_column:pair_column+2].abs().sum(-1) > 0
            landings = truth[..., INDEX['pad_1']:INDEX['pad_8']+1]
            demonstrated = self._pair_logits(reference, previous_rows)
            proposed = self._pair_logits(observed[:, :-1], previous_rows)
            execution = execution + _average(
                .5 * (binary(demonstrated, landings) + binary(proposed, landings)), weight * moving_pair)
        # Multiple hypotheses compete by how well they explain the reference.
        # There is no reward for frequency or for reselecting one's own idea.
        error = (proposals[:, :-1] - reference.detach()[:, :, None]).square().mean(-1)
        mixture = scores[:, :-1, :CHOICES].log_softmax(-1) - error / .08
        # Score reference utility against the same readout with no code.
        neutral = self.execute.bias.detach().float().expand_as(goal)
        use = (distance(neutral, goal) - fit.detach()).clamp(0., .05) * 20
        gate = F.binary_cross_entropy_with_logits(scores[:, :-1, -1], use, reduction='none')
        selection = _average(-mixture.logsumexp(-1) + gate, weight)
        if arrived is not None:
            # Both ranks are supervised by the human continuation. The
            # initial decision never becomes a target for the second one.
            confirmed = arrived[:, :-1]
            adjusted = confirmed[..., :CHOICES].log_softmax(-1) - error / .08
            commit = F.binary_cross_entropy_with_logits(confirmed[..., -1], use, reduction='none')
            selection = .5 * (selection + _average(-adjusted.logsumexp(-1) + commit, weight))
        selection = selection + self._different_continuations(
            batch['levare_group_facts'], proposals[:, :-1], reference, signatures, weight)
        ranks = None
        if starts is not None and arrived is not None:
            cost, ranks = self._start_cost(reference, proposals, scores, arrived, starts, weight,
                                           opening, adjustment)
            selection = selection + .5 * cost
        loss = .05 * recognition + .05 * selection + .03 * execution + .05 * contact
        metrics = dict(levare_group_mass=weight.sum().detach(), levare_group_loss=loss,
                       levare_recognition_loss=recognition.detach(),
                       levare_selection_group_loss=selection.detach(),
                       levare_interaction_loss=contact.detach(), levare_execution_loss=execution.detach())
        if ranks is not None:
            metrics['levare_start_ranks'] = ranks
        if hasattr(self, 'preparation') and 'levare_prep_response' in batch:
            metrics['levare_preparation_loss'] = self.preparation.response_loss(
                reference, proposals[:, :-1], scores[:, :-1],
                arrived[:, :-1] if arrived is not None else None, batch['levare_prep_response'], weight,
                preference[:, :-1])
        return reference, metrics

    def _start_adjustment(self, landing):
        timing = self._start_timing(landing[..., :1].remainder(1.), landing[..., 1:])
        return self.start_clock(timing).float()

    def _arrive(self, prepared, landing, plan, adjustment=None, response=None):
        # Re-rank the SAME possible continuations exactly once, when the
        # writer finishes the fractional beat. No selected ID or sampled
        # confidence is fed back. Reuse the counter draw to isolate new facts.
        hidden, proposals, scores, anchor = prepared
        grid = plan['music_beats'].masked_fill(~plan['mask'], float('inf')).contiguous()
        at = (torch.searchsorted(grid, landing[..., 0].contiguous(), right=True) - 1).clamp_min(0)
        change = self.music(_gather(plan['vectors'], at) - _gather(plan['vectors'], anchor))
        if adjustment is None:
            adjustment = self._start_adjustment(landing)
        cue = torch.cat((hidden, change, landing[..., 1:], adjustment.detach().tanh()), -1)
        direct = None
        if hasattr(self, 'preparation'):
            _, preference, direct = self.preparation.read(plan, landing[..., 0])
            scores = scores + self.preparation.bonus(proposals, preference)
        articulation = None
        if hasattr(self, 'phrasing'):
            choice, change, articulation = self.phrasing.after(plan, landing, proposals)
            scores = scores + choice
            change = F.pad(change, (8, WRITER_WIDTH - 8 - 2*len(KINDS) + 1))
            response = change if response is None else response + change
        return scores + self.arrival(cue).float(), direct, response, articulation

    def reprise_bias(self, evidence):
        if not hasattr(self, 'motion_reprise'):
            return self.reprise(evidence)
        from .reprise import WIDTH as ROLE_WIDTH
        roles = self.reprise(evidence[..., :ROLE_WIDTH])
        pads = self.motion_reprise(evidence[..., ROLE_WIDTH:])
        return torch.cat((pads, roles[..., 8:]), -1)

    def _post_time(self, landing):
        if not hasattr(self, 'reprise'):
            return landing, None
        # No route to the time prediction or the planner. The read is made
        # once and shared by guided and unguided writing at the same beat.
        return landing[..., :LANDING_WIDTH], self.reprise_bias(landing[..., LANDING_WIDTH:])

    def _project(self, hidden, code, facts, direct=None, response=None, timing=None):
        delta = self.write(torch.cat((hidden, code), -1)).tanh() * .35
        if direct is not None:
            density = facts[:, HISTORY-1:, INDEX['density']:INDEX['density']+1]
            delta = delta + self.preparation.writer(direct, density)
        if timing is not None:
            delta = delta + timing.to(delta.dtype)
        actions = self._action_delta(code, facts)
        if response is not None:
            actions = actions + response
        return torch.cat((delta, actions.to(delta.dtype)), -1)

    def arrive_stream(self, prepared, landing, plan, batch, facts):
        hidden, proposals, _, anchor = prepared
        landing, response = self._post_time(landing)
        scores, direct, response, articulation = self._arrive(prepared, landing, plan, response=response)
        code, _ = self._select(scores, proposals, batch, anchor)
        if 'levare_group_override' in batch:
            code = batch['levare_group_override'].expand_as(code)
        delta = self._project(hidden, code, facts, direct, response, articulation)
        if hasattr(self, 'interval'):
            from .intervals import COUNT
            delta = F.pad(delta, (0, COUNT))
        return delta

    def forward(self, batch, plan, *, learn=False):
        guide = timing = None
        if hasattr(self, 'phrasing'):
            guide, timing = self.phrasing.before(plan, batch['levare_group_clock'][..., 0])
        outputs = self.propose_groups(batch['levare_group_facts'], batch['levare_group_clock'], plan,
                                      batch.get('levare_author'), guide)
        hidden, proposals, scores, _, active, close, anchor, _, preference, direct = outputs
        # Re-evaluate the same candidates at the chosen beat. Do not add
        # the pre-timing vote a second time or store it in the next event.
        prepared = (hidden, proposals, scores, anchor)
        if preference is not None:
            scores = scores + self.preparation.bonus(proposals, preference)
            outputs = (*outputs[:2], scores, *outputs[3:])
        chosen, indices = self._select(scores, proposals, batch, anchor)
        initial, early = indices, chosen
        early_cue = direct
        arrived = adjustment = response = echo = None
        articulation = timing
        if self.author_context and 'levare_landing' in batch:
            landing, echo = self._post_time(batch['levare_landing'])
            adjustment = self._start_adjustment(landing)
            arrived, direct, response, articulation = self._arrive(prepared, landing, plan, adjustment, echo)
            chosen, indices = self._select(arrived, proposals, batch, anchor)
        metrics = {}
        causal = chosen
        if learn and chosen.size(1) > 1:
            reference, metrics = self._learn(batch, outputs, chosen, arrived, adjustment)
            probability = demonstration_probability(self.progress)
            if self.training and probability > 0:
                # Draw in both arms of the ablation to keep subsequent dropout
                # aligned. The teacher still supervises the proposal losses.
                guide = torch.rand_like(reference[..., 0]) < probability
                if self.demonstrations and 'levare_turns' not in batch:
                    guide &= batch['levare_group_weight'][:, :-1] > 0
                    guided = torch.where(guide[..., None], reference, chosen[:, :-1])
                    chosen = torch.cat((guided, chosen[:, -1:]), dim=1)
        if 'levare_group_override' in batch:
            chosen = batch['levare_group_override'].expand_as(chosen)
            early = chosen
        facts = batch['levare_group_facts']
        if self.author_context and causal is not chosen and 'levare_group_override' not in batch:
            # A demonstration summarizes a whole future movement. Teach its
            # output mapping at this decision only, never store the answer in
            # a decoder state that subsequent time predictions can attend to.
            auxiliary = self._project(hidden, causal, facts, direct, response, articulation)
            actions = self._action_delta(chosen, facts)
            if response is not None:
                actions = actions + response
            delta = torch.cat((auxiliary[..., :self.write.out_features], actions.to(auxiliary.dtype)), -1)
        else:
            delta = self._project(hidden, chosen, facts, direct, response, articulation)
            auxiliary = delta if causal is chosen else self._project(hidden, causal, facts, direct, response, articulation)
        if arrived is not None:
            # Before F: only the initial score and completed prefix are
            # available. Even scheduled demonstrations are post-time only.
            before = self._project(hidden, early, facts, early_cue, timing=timing)
            delta = torch.stack((before, delta), 2).flatten(1, 2)
            auxiliary = delta if causal is chosen else torch.stack((before, auxiliary), 2).flatten(1, 2)
            scores = arrived
        if hasattr(self, 'interval'):
            votes, prior, heard = self.interval(plan, facts, batch['levare_group_clock'])
            if plan.get('mute_interval', False):
                votes = torch.zeros_like(votes)
            if learn and votes.size(1) > 1:
                metrics.update(self.interval.objective(prior, heard, batch))
            if arrived is not None:
                votes = torch.stack((votes, torch.zeros_like(votes)), 2).flatten(1, 2)
            shared = auxiliary is delta
            votes = votes.to(delta.dtype)
            delta = torch.cat((delta, votes), -1)
            auxiliary = delta if shared else torch.cat((auxiliary, votes), -1)
        if arrived is not None and echo is not None and not self.training and learn:
            metrics['levare_reprise_bias'] = echo[..., 8:8+len(KINDS)]
            if hasattr(self, 'motion_reprise'):
                metrics['levare_motion_bias'] = echo[..., :8]
        result = dict(delta=delta, causal=auxiliary, metrics=metrics, choice=indices,
                    prepared=prepared, initial_choice=initial,
                    confidence=scores[..., -1].sigmoid(), active=active, close=close)
        if self.training and learn and 'levare_turns' in batch:
            result['turn_scores'] = scores
        return result
