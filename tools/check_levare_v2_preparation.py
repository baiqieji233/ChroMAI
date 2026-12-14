"""Small controlled checks for Levare anticipation, without user data or saved weights."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import torch

from maichart.event_timing import EventPoint, EventTempo
from maichart.levare.author_context import Sections, WIDTH as AUTHOR_WIDTH
from maichart.levare.data import _quality_curve
from maichart.levare.group_data import HISTORY, PARALLEL_WIDTH, movement_starts, observations
from maichart.levare.groups import ConfigurationGroups
from maichart.levare.landmarks import CUES
from maichart.levare.pressure import FIELDS, TARGET_WIDTH, chart_pressure, targets
from maichart.tempo_clock import TempoClock


def check_recording():
    # Same tempo, same prefix, same clockwise movement. Only the later
    # subdivision changes; a chart slice must not manufacture a second entry.
    clock = TempoClock([EventTempo(Fraction(0), 180.)], 0.)
    first = [EventPoint(Fraction(i, 6), str(i % 8 + 1)) for i in range(13)]
    for step, direction in ((Fraction(1, 8), 1), (Fraction(1, 6), 0), (Fraction(1, 4), -1)):
        points = first + [EventPoint(2 + i*step, str((i+12) % 8 + 1)) for i in range(1, 14)]
        times = clock.at_floats([float(p.beat) for p in points])
        facts = observations(points, clock, sections=Sections((0., 3.), (0,), (0.,)), parallel_sweeps=True)
        starts = movement_starts(facts, np.ones(len(times), bool))
        song = SimpleNamespace(points=points, audio=SimpleNamespace(duration_sec=3.),
                               quality={}, learning_role='full')
        truth, _ = targets(song, facts, starts, times, times, _quality_curve)
        assert np.sign(truth[10, 2]) == direction
        assert truth[10, 3] == abs(direction) and truth[10, 5] == 0.
        if direction:
            assert abs(np.expm1(truth[10, 4]) - (times[12]-times[10])) < 1.e-6
    points = [EventPoint(Fraction(i, 8), text) for i, text in
              enumerate(('1-5[8:1]*-3[8:1]', '12', '1-5-7[4:1]', 'A3/C'))]
    rate, width = chart_pressure(points, clock, [0., 2.])
    np.testing.assert_allclose(rate, [(7+3*.45)/1.2, 0.])
    assert width == 1.2


def check_forecast():
    # Isolate the audio path. The current query is identical across rows.
    # A following acoustic state is the only available discriminative signal.
    head = ConfigurationGroups(32, parallel_sweeps=True, author_context=True, preparation=True).preparation
    states = torch.zeros(2, 2, 32)
    states[0, 1, 0], states[1, 1, 0] = 1., -1.
    mask = torch.ones(2, 2, dtype=torch.bool)
    target = torch.zeros(2, 2, TARGET_WIDTH)
    target[:, 0, -1] = 1.
    target[:, 0, 0] = torch.tensor([2., 1.])
    target[:, 0, 1] = torch.tensor([.6, -.6])
    target[:, 0, 3] = 1.
    inputs = dict(levare_prep_owner=torch.tensor([[0, 1], [0, 1]]),
                  levare_prep_valid=mask, levare_music_mask=mask,
                  levare_prep_cues=torch.zeros(2, 2, CUES),
                  levare_prep_seconds=torch.zeros(2, 2), levare_prep_beats=torch.zeros(2, 2))
    optimizer = torch.optim.AdamW(head.predict.parameters(), lr=.003)
    for _ in range(60):
        prediction = head.forecast(states, inputs)
        loss = head.forecast_loss(prediction, dict(levare_prep_target=target))['levare_pressure_loss']
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    result = head.forecast(states, inputs)['prep_raw'][:, 0, 1].tanh()
    torch.testing.assert_close(result, target[:, 0, 1], rtol=0., atol=.08)
    swapped = head.forecast(states.flip(0), inputs)['prep_raw'][:, 0, 1].tanh()
    torch.testing.assert_close(swapped, result.flip(0))
    print('Future-only cue check, predicted trends:', result.detach().tolist())


def check_validation():
    from maichart.levare.preparation import validation_batch, validation_summary, validation_totals
    # The same chart is split, shuffled and repeated. A second authored
    # chart can have exactly the same recording but a distinct chart index.
    seen = set()
    truth = torch.zeros(3, 3, TARGET_WIDTH)
    truth[..., -1] = 1.
    truth[..., 1] = torch.tensor([.5, -.5, .5])
    batch = dict(levare_pressure_chart=(7, 7, 8), levare_prep_target=truth)
    first = validation_batch(batch, seen)
    assert first['levare_pressure_rows'].tolist() == [True, False, True]
    assert 'levare_prep_target' not in validation_batch(batch, seen)
    assert 'levare_prep_target' in batch
    prior = torch.zeros(3, 3, 2)
    prior[..., 1] = truth[..., 1]
    raw = torch.zeros(3, 3, len(FIELDS))
    raw[..., 1] = torch.tensor([.3, .3, .02])
    plan = dict(prep_prior=prior, prep_log_level=torch.zeros(3, 3), prep_raw=raw,
                prep_valid=torch.ones(3, 3, dtype=torch.bool))
    totals = validation_totals(plan, first)
    assert totals[0].tolist() == [0., 6., 2., 2., 6.]
    summary = validation_summary(totals)
    assert summary['validation_pressure_prior_mae'] == 1.
    assert summary['validation_pressure_prior_direction'] == 1.
    for key in ('direction', 'flat', 'opposite'):
        assert summary['validation_pressure_' + key] == 1/3
    del plan['prep_prior']
    assert validation_summary(validation_totals(plan, first))['validation_pressure_prior_mae'] is None
    truth[..., -1] = 0.
    assert all(v is None for v in validation_summary(validation_totals(plan, first)).values())


def check_choices():
    # Two points in *one* song. Current music, preceding density and the
    # three candidate vectors are identical. Only the later sound changes.
    from maichart.levare.pressure import RESPONSE
    head = ConfigurationGroups(32, parallel_sweeps=True, author_context=True, preparation=True).preparation
    states = torch.zeros(1, 5, 32)
    states[0, 1, 0], states[0, 3, 0] = 1., -1.
    mask = torch.ones(1, 5, dtype=torch.bool)
    grid = torch.arange(5)[None]
    at = grid[:, 0:4:2].float()
    inputs = dict(levare_prep_owner=grid, levare_music_mask=mask, levare_prep_valid=mask,
                  levare_prep_cues=torch.zeros(1, 5, CUES), levare_prep_seconds=grid.float(),
                  levare_prep_beats=grid.float())
    truth = torch.zeros(1, 5, TARGET_WIDTH)
    truth[0, 0:4:2, -1] = 1.
    truth[0, 0:4:2, 0] = torch.tensor([2., 1.])
    truth[0, 0:4:2, 1] = torch.tensor([.6, -.6])
    response = torch.zeros(1, 2, len(RESPONSE) + 1)
    response[0, :, :2] = torch.eye(2)
    response[..., -1] = 1.
    options = torch.randn(1, 1, 3, head.reply.in_features).tanh().expand(-1, 2, -1, -1)
    examples = options[:, 0, :2]
    weight = torch.ones(1, 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01)

    def act(music):
        plan = head.forecast(music, inputs)
        _, preference, cue = head.read(plan, at)
        votes = head.bonus(options, preference)
        write = head.writer(cue, torch.ones_like(cue[..., :1]))
        return plan, preference, votes, write

    for _ in range(90):
        plan, preference, scores, write = act(states)
        fit = head.forecast_loss(plan, dict(levare_prep_target=truth))['levare_pressure_loss']
        rank = head.response_loss(examples, options, scores, scores, response, weight, preference)
        # A fixed, tiny downstream readout stands in for the full decoder.
        execution = torch.nn.functional.cross_entropy(write[0, :, :2], torch.arange(2))
        optimizer.zero_grad(set_to_none=True)
        (fit + rank + execution).backward()
        optimizer.step()
    head.eval()
    head.updates.fill_(1)
    with torch.no_grad():
        _, _, votes, write = act(states)
        _, _, switched, rewritten = act(states[:, [0, 3, 2, 1, 4]])
        assert votes[0, :, :3].argmax(-1).tolist() == [0, 1]
        assert write[0, :, :2].argmax(-1).tolist() == [0, 1]
        torch.testing.assert_close(switched, votes.flip(1))
        torch.testing.assert_close(rewritten, write.flip(1))
        _, _, neutral, _ = act(torch.zeros_like(states))
        torch.testing.assert_close(neutral[:, 0], neutral[:, 1])
    print('Swapping only future music reversed the earlier choice and writer cue.')


@torch.inference_mode()
def check_replay(reprise=False, motion=False, interval=False):
    from maichart.composer_v2.cuda_decoder import CudaDecoderRuntime
    from maichart.levare.reprise import WIDTH as REPRISE_WIDTH
    model = ConfigurationGroups(32, parallel_sweeps=True, author_context=True, preparation=True,
                                reprise=reprise, phrasing=reprise, motion_reprise=motion, interval=interval).cuda().eval()
    if motion:
        model.motion_reprise.gain.fill_(.03)
    if reprise:
        model.reprise.slopes.normal_(0., .02)
        for layer in (model.phrasing.prepare, model.phrasing.arrival, model.phrasing.action, model.phrasing.time):
            layer.weight.normal_(0., .02)
    model.write.weight.normal_(0., .05)
    model.arrival.weight.normal_(0., .1)
    model.preparation.write.weight.normal_(0., .05)
    runtime = CudaDecoderRuntime([])
    runtime.stream = torch.cuda.current_stream()
    def random(*shape):
        return torch.randn(*shape, device='cuda')
    plan = dict(music_beats=torch.arange(16, device='cuda')[None].float(),
                mask=torch.ones(1, 16, dtype=torch.bool, device='cuda'),
                vectors=random(1, 16, 32), global_music=random(1, 4, 32),
                section_profile=random(1, 16, 5), next_section_change=random(1, 16, 5),
                prep_grid=torch.arange(32, device='cuda')[None]/2.,
                prep_signal=random(1, 32, model.preparation.translate.out_features + len(FIELDS)+1))
    options = dict(intent_seed=501, intent_top_p=.92, intent_temperature=.8)
    if reprise:
        from maichart.levare.phrasing import CUES
        plan.update(pulse_grid=torch.arange(500, device='cuda')[None].float()/25,
                    pulse_cues=random(1, 500, CUES).tanh())
    facts = torch.zeros(1, HISTORY, PARALLEL_WIDTH, device='cuda')
    if interval:
        from maichart.levare.group_data import PARALLEL_INDEX
        model.interval.gain.fill_(.03)
        facts[..., PARALLEL_INDEX['valid']] = 1.
        plan.update(interval_wave=random(1, 500, 20), interval_level=random(1, 1))
    retained = []
    for i in (0, 2, 9, 12, 2):
        values = (facts, torch.tensor([[[i, 1.]]], device='cuda'), random(1, 1, AUTHOR_WIDTH))
        stage = model(dict(options, levare_group_facts=facts, levare_group_clock=values[1],
                           levare_author=values[2]), plan)
        graph = runtime.group_step(model, plan, options, values, arriving=False)
        assert graph is not None, runtime.report
        retained.append((graph, (stage['delta'], *stage['prepared'])))
    # Read the retained results out of order, after several graph replays.
    for fast, slow in reversed(retained):
        for a, b in zip(fast, slow, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        t = random(1, 1, 6 + (REPRISE_WIDTH if reprise else 0) + (8 if motion else 0))
        reference = model.arrive_stream(slow[1:], t, plan, options, facts)
        actual, = runtime.group_step(model, plan, options, (facts, t, *fast[1:]), arriving=True)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert runtime.report['group_reads'] == 10


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(113)
    check_recording()
    check_forecast()
    check_validation()
    check_choices()
    if torch.cuda.is_available() and torch.version.cuda:
        check_replay()
        check_replay(reprise=True)
        check_replay(reprise=True, motion=True)
        check_replay(reprise=True, motion=True, interval=True)
        print('CUDA candidate replay and rollback matched exactly.')
    print('PASS: Chart;Gate pressure, preparation and unchanged movement.')
