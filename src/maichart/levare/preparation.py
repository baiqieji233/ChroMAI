"""Audio-only forecast and a small, bounded influence on the existing writer."""
import torch
from torch import nn
from torch.nn import functional as F

from .landmarks import CUES
from .pressure import FIELDS, OBSERVED, RESPONSE


def _rows(values, at):
    return values.gather(1, at[..., None].expand(-1, -1, values.size(-1)))


def _average(x, weight):
    return (x * weight).sum() / weight.sum().clamp_min(1.e-6)


def validation_batch(batch, seen, name='pressure'):
    """Count a whole forecast on the first *visited* slice, even in partial validation."""
    key = 'levare_' + name + '_chart'
    if key not in batch:
        return batch
    batch = dict(batch)
    selected = []
    for chart in batch.pop(key):
        selected.append(chart not in seen)
        seen.add(chart)
    prefix = 'levare_prep' if name == 'pressure' else 'levare_' + name
    if not any(selected):
        # The writer still reads the audio-only prediction. Skip transferring
        # and scoring the repeated chart labels on subsequent slices.
        batch.pop(prefix + '_target', None)
    elif not all(selected):
        batch['levare_' + name + '_rows'] = torch.tensor(selected, dtype=torch.bool)
    return batch


def validation_totals(plan, batch):
    """Independent of token loss, sample length and the rank of the chosen idea."""
    truth = batch['levare_prep_target']
    weight = truth[..., OBSERVED] * plan['prep_valid']
    if 'levare_pressure_rows' in batch:
        weight = weight * batch['levare_pressure_rows'][:, None]
    target = truth[..., 0].expm1()
    marked = weight * (truth[..., 1].abs() >= .25)

    def measure(level, direction):
        flat = direction.abs() <= .05
        correct = ((direction * truth[..., 1]) > 0) & ~flat
        return torch.stack(((weight * (level - target).abs()).sum(), weight.sum(),
                            (marked * correct).sum(), (marked * flat).sum(), marked.sum()))

    predicted = measure(plan['prep_log_level'].clamp_max(10).expm1(), plan['prep_raw'][..., 1].tanh())
    prior = plan.get('prep_prior')
    baseline = (measure(prior[..., 0].clamp_max(10).exp(), prior[..., 1].tanh())
                if prior is not None else torch.zeros_like(predicted))
    return torch.stack((predicted, baseline))


def validation_summary(totals):
    (error, mass, matched, flat, marked), (prior_error, prior_mass, prior_hit, _, prior_marked) = totals.tolist()
    return dict(validation_pressure_mae=error / mass if mass else None,
                validation_pressure_direction=matched / marked if marked else None,
                validation_pressure_flat=flat / marked if marked else None,
                validation_pressure_opposite=max(0., marked - flat - matched) / marked if marked else None,
                validation_pressure_prior_mae=prior_error / prior_mass if prior_mass else None,
                validation_pressure_prior_direction=prior_hit / prior_marked if prior_marked else None)


def pressure_prior(rates, widths, times):
    """Convert the enhanced curve's two *predicted* rates into local pressure.

    Integrate on the recording clock, including partial last cells and
    right-padded recordings. The 1.2 s minimum is only the initial estimate.
    The supervised statistic uses the human chart's own adaptive window.
    """
    mass = rates[..., 0] + 1.45 * rates[..., 1]
    area = F.pad((mass * widths).cumsum(1), (1, 0))
    step = widths.amax(1, keepdim=True).clamp_min(1.)
    end = widths.sum(1, keepdim=True)
    # Five boundaries give the current and adjacent half-offset windows.
    query = torch.cat((times-1.2, times-.6, times, times+.6, times+1.2), 1)
    t = query.clamp_min(0.).minimum(end)
    index = (t / step).long().clamp_max(mass.size(1)-1)
    integral = area.gather(1, index) + (t-index*step) * mass.gather(1, index)
    a, b, mid, c, d = integral.chunk(5, 1)
    current = ((c-b)/1.2).clamp_min(0.)
    direction = ((d-mid)/1.2).clamp_min(0.).log1p() - ((mid-a)/1.2).clamp_min(0.).log1p()
    return torch.stack((current.clamp_min(.001).log(), direction), -1)


class Preparation(nn.Module):
    """Reuse the song encoder and the existing three local candidate codes.

    Only human targets train the forecast. A separate readout learns to
    translate it into useful pre-timing context and candidate preferences.
    No scoring term depends on a previously selected candidate.
    """

    def __init__(self, state_width, hidden_width, code_width, writer_width):
        super().__init__()
        self.hidden_width = hidden_width
        self.predict = nn.Sequential(nn.Linear(2*state_width + CUES + 2, 64), nn.GELU(),
                                     nn.Linear(64, len(FIELDS)))
        self.translate = nn.Linear(len(FIELDS) + 1, hidden_width + len(RESPONSE), bias=False)
        self.reply = nn.Linear(code_width, len(RESPONSE))
        self.write = nn.Linear(2 * (len(FIELDS)+1), writer_width, bias=False)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.translate.weight)
        # Preserve an existing density forecast while learning its residual.
        with torch.no_grad():
            self.predict[-1].weight[:2].zero_()
            self.predict[-1].bias[:2].zero_()
            self.predict[-1].bias[5:] = -1.5
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    def forecast(self, states, batch):
        owner, valid = batch['levare_prep_owner'], batch['levare_prep_valid']
        following = (owner + 1).minimum(batch['levare_music_mask'].sum(1, keepdim=True)-1)
        states = F.layer_norm(states.float(), (states.size(-1),))
        at = _rows(states, owner)
        after = _rows(states, following)
        acoustic = batch['levare_prep_cues']
        prior = batch.get('levare_pressure_prior')
        if prior is None:
            # Also support checkpoints trained without the enhanced curve.
            prior = acoustic.new_zeros((*owner.shape, 2))
            prior[..., 0] = 1.6
        correction = self.predict(torch.cat((at, after-at, acoustic, prior), -1)).float()
        raw = torch.cat((correction[..., :2] + prior, correction[..., 2:]), -1)
        likelihood = raw[..., 3:4].sigmoid()
        level = F.softplus(raw[..., :1])
        pace = raw[..., 1:3].tanh()
        eta = F.softplus(raw[..., 4:5])
        needs = raw[..., 5:].sigmoid()
        # The continuous pressure signal is useful through rests too.
        # A possible change in layout is discounted by its own evidence.
        average = (level * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        cues = torch.cat((level - average, (level - average).abs(), pace[..., :1], pace[..., 1:] * likelihood,
                          likelihood, torch.exp(-eta) * likelihood, needs * likelihood), -1)
        # Shared preferences belong to the ordinary writer. This connection
        # only explains why this position differs from the rest of this song.
        cues = cues.detach()
        typical = (cues * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        local = cues - typical
        # Keep subtle changes audible beside absolute pressure. A floor on
        # the scale prevents flat recordings from amplifying numerical noise.
        variance = (local.square() * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        local = (local * torch.rsqrt(variance + .25**2)).tanh()
        signal = torch.cat((self.translate(local).float().tanh(), local), -1)
        if not self.training:
            signal = signal * self.updates.gt(0)
        return dict(prep_raw=raw, prep_log_level=level.squeeze(-1),
                    prep_grid=batch['levare_prep_beats'].masked_fill(~valid, float('inf')).contiguous(),
                    prep_seconds=batch['levare_prep_seconds'], prep_valid=valid,
                    prep_signal=signal)

    def read(self, plan, beat):
        # The recording and its forecasts are shared by every branch.
        grid = plan['prep_grid']
        index = (torch.searchsorted(grid, beat.contiguous(), right=True) - 1).clamp_min(0)
        return _rows(plan['prep_signal'], index).split(
            (self.hidden_width, len(RESPONSE), len(FIELDS)+1), dim=-1)

    def writer(self, cue, observed_density):
        # A build-up can change the next timing even without switching
        # candidates. Only completed history modulates the prediction.
        # No note deficit, reward, quota or persistent predicted state.
        recent = torch.tanh(observed_density - 1.5)
        values = torch.cat((cue, cue * recent), -1)
        return .35 * self.write(values).tanh()

    def bonus(self, proposals, preference):
        # Bounded compatibility. The chord/pace/etc. answers are supervised
        # independently; a ranker cannot revise them in its own favour.
        support = self.reply(proposals.detach()).detach().float().sigmoid()
        distinct = support - support.mean(-2, keepdim=True)
        score = .6 * (distinct * preference.unsqueeze(-2)).sum(-1).tanh()
        return F.pad(score, (0, 1))

    def forecast_loss(self, plan, batch):
        truth = batch['levare_prep_target']
        weight = truth[..., OBSERVED] * plan['prep_valid']
        raw = plan['prep_raw']
        target = truth[..., 0]
        # Huber on log pressure limits the effect of outliers. No inference
        # constraint, upper bound, event quota or forced change of pattern.
        level = plan['prep_log_level']
        fit = F.smooth_l1_loss(level, target, beta=.25, reduction='none')
        pace = raw[..., 1:3].tanh()
        trend = F.smooth_l1_loss(pace[..., 0], truth[..., 1], beta=.25, reduction='none')
        pressure = _average(fit + trend, weight)
        change = truth[..., 3]
        active = weight * change
        direction = F.smooth_l1_loss(pace[..., 1], truth[..., 2], beta=.25, reduction='none')
        moment = F.smooth_l1_loss(F.softplus(raw[..., 4]), truth[..., 4], beta=.25, reduction='none')
        onset = F.binary_cross_entropy_with_logits(raw[..., 3], change, reduction='none')
        needs = F.binary_cross_entropy_with_logits(raw[..., 5:], truth[..., 5:OBSERVED], reduction='none')
        forecast = _average(onset, weight) + _average(moment + direction + needs.mean(-1), active)
        return dict(levare_pressure_loss=pressure, levare_anticipation_loss=forecast,
                    levare_pressure_mass=weight.sum().detach())

    def response_loss(self, reference, proposals, before, after, response, weight, preference):
        """Supervise what each option sets up, with both rankings scored on the human answer."""
        answer = response[..., :-1]
        weight = weight * response[..., -1]
        logits = self.reply(torch.cat((reference.unsqueeze(2), proposals), 2)).float()
        bce = F.binary_cross_entropy_with_logits(logits, answer.unsqueeze(2).expand_as(logits), reduction='none')
        cost = (bce * (1. + 2. * answer.unsqueeze(2))).mean(-1)
        # A neutral example is valid, and multiple options may be equally good.
        def risk(scores):
            return -(scores[..., :-1].log_softmax(-1) - cost[..., 1:]).logsumexp(-1)
        expected = risk(before)
        if after is not None:
            expected = .5 * (expected + risk(after))
        # Matched contrast within a recording. A location-independent bias
        # cannot win here: every positive and alternative has equal total
        # weight. Constant attributes and unobserved rows have no vote.
        # Compare only the pre-timing forecast, never the eventual beat.
        mass = weight[..., None]
        yes, no = mass * answer, mass * (1.-answer)
        positive, other = yes.sum(1), no.sum(1)
        meaningful = torch.minimum(positive, other)
        relative = preference * 2.
        hit = (F.softplus(-relative) * yes).sum(1) / positive.clamp_min(1.e-6)
        miss = (F.softplus(relative) * no).sum(1) / other.clamp_min(1.e-6)
        contrast = _average(.5 * (hit + miss), meaningful)
        return _average(cost[..., 0] + expected, weight) + contrast


def report(plan, points, clock, enabled):
    """Keep prediction and retained chart separate, in recording seconds."""
    from .pressure import NEEDS, POLICY, chart_pressure
    valid = plan['prep_valid'][0]
    seconds = plan['prep_seconds'][0, valid].cpu().numpy()
    raw = plan['prep_raw'][0, valid].float().cpu()
    pressure = plan['prep_log_level'][0, valid].float().cpu().clamp_max(10).expm1()
    actual, span = chart_pressure(points, clock, seconds)
    signed = raw[:, 1:3].tanh().tolist()
    change = raw[:, 3].sigmoid().tolist()
    lead = F.softplus(raw[:, 4]).clamp_max(10).expm1().tolist()
    needs = raw[:, 5:].sigmoid().tolist()
    values = [dict(time_sec=round(float(t), 5), predicted=round(float(y), 4), written=round(float(w), 4),
                   trend=round(s[0], 4), pace_change=round(s[1], 4), change=round(p, 4),
                   lead_sec=round(d, 4), needs=[round(v, 4) for v in n])
              for t, y, w, s, p, d, n in zip(seconds, pressure.tolist(), actual, signed, change, lead, needs)]
    return dict(policy=POLICY, enabled=enabled, units='weighted_notes_per_second',
                written_window_sec=span, need_channels=list(NEEDS), points=values)
