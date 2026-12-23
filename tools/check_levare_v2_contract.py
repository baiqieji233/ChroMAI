"""CPU smoke test for family routing, v1 migration and exact v2 recovery."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import wave


def fixture(root, *, holdout=False):
    split = 'holdout' if holdout else 'train'
    audio = root / f'{split}.wav'
    with wave.open(str(audio), 'wb') as stream:
        stream.setparams((1, 2, 24000, 0, 'NONE', 'PCM'))
        stream.writeframes(bytes(24000 * 2 * (13 if holdout else 12)))
    chart = root / f'{split}.txt'
    contacts = ('1,2,3,4,', '1,2,1,2,', '1-5[8:1],,,6,', '7,6,5,4,')
    if holdout:
        contacts = tuple(reversed(contacts))
    chart.write_text('&first=0\n&lv_5=12\n&inote_5=(120){8}' + ''.join(contacts) * 2 + 'E\n',
                     encoding='utf-8')
    manifest = root / f'{split}.json'
    manifest.write_text(json.dumps(dict(songs=[dict(
        song_id=split, maidata_path=str(chart), audio_path=str(audio),
        difficulties=[dict(difficulty_index=5, level_raw='12', has_chart=True)])])), encoding='utf-8')
    return manifest


def check_token_only(root, run, source, checked):
    """Exercise the real optimizer, validation and checkpoint paths on a trained v2."""
    import torch
    from maichart.composer_v2.checkpoint import inspect_payload, read
    from maichart.composer_v2.training_output import weight_names
    from maichart.levare.groups import ConfigurationGroups
    from maichart.levare.model import Levare

    family = 'levare_v2'
    last, _, inference = weight_names(family)
    parent = read(source)
    counters = ('levare_group_updates', 'levare_preparation_updates', 'levare_phrasing_updates')
    original_loss, original_group = Levare.loss, ConfigurationGroups.forward
    observed = []

    def check_group(model, batch, plan, *, learn=False):
        if model.training:
            assert not learn and not model.demonstrations
        return original_group(model, batch, plan, learn=learn)

    def check_loss(model, output, batch):
        loss, metrics = original_loss(model, output, batch)
        if model.training:
            assert model.auxiliary_scale == 0. and set(output) == {'logits'}
            assert not {'levare_plan_actions', 'levare_section_target', 'levare_edit_example',
                        'levare_preferences', 'levare_prep_target', 'levare_pulse_target',
                        'curve_counts', 'levare_material_ids', 'levare_group_weight',
                        'route_positions', 'gesture_positions'} & batch.keys()
            # Recompute the weighted CE independently, including its gradient.
            # Some windows already have their ignored positions removed from logits.
            active = batch['labels'] != -100
            weights = (batch['token_weights'] * batch['sample_weight'][:, None])[active]
            logits = output['logits']
            scores = logits[active] if logits.ndim == 3 else logits
            costs = -scores.float().log_softmax(-1).gather(1, batch['labels'][active].unsqueeze(1)).squeeze(1)
            expected = (costs * weights).sum() / weights.sum().clamp_min(1.)
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(torch.autograd.grad(loss, logits, retain_graph=True)[0],
                                       torch.autograd.grad(expected, logits)[0])
            observed.append(float(weights.sum()))
        return loss, metrics

    first, resumed = root / 'token_only', root / 'resume_token_only'
    initialize = ('--init-checkpoint', str(source), '--levare-auxiliary-scale', '0')
    with patch.object(Levare, 'loss', check_loss), patch.object(ConfigurationGroups, 'forward', check_group):
        for step, path, args in (
            (1, first, initialize),
            (2, resumed, ('--resume', str(first / last))),
        ):
            observed.clear()
            run(family, path, *checked, *args, '--max-steps', str(step))
            payload = read(path / last)
            assert inspect_payload(payload)['can_resume']
            contract = payload['training_contract']['levare']
            assert contract['auxiliary_scale'] == 0. and contract['demonstrations'] == 'off'
            assert set(payload['training_contract']['hand_labels']) == {'validation'}
            point = next(row for row in run.progress if row['stage'] == 'training')
            assert point['optimizer_steps'] == step and point['objective_loss'] == point['loss'] > 0.
            assert observed and abs(sum(observed) - point['token_weight_sum']) < 1.e-4
            assert all(point.get(name) is None for name in ('full_strength_objective_loss', 'curve_loss',
                       'future_configuration_loss', 'slide_geometry_loss', 'hand_plan_loss', 'hand_memory_loss'))
            for audit in (point, payload['supervision_audit']):
                assert audit['levare_auxiliary_scale'] == audit['levare_demo_probability'] == 0.
                assert audit['levare_token_only'] is True
                assert audit['levare_losses'] == {}
                for name in counters:
                    assert audit[name] == parent['supervision_audit'][name] > 0
            # The predicted groups still inform the writer. AdamW must leave
            # the unused sound readout alone, including its weight decay.
            weights = payload['model_state_dict']
            original = parent['model_state_dict']
            assert torch.equal(weights['levare_sound_readout.weight'], original['levare_sound_readout.weight'])
            for name in ('output_bias', 'levare_group.write.weight'):
                assert not torch.equal(weights[name], original[name]), name
            validation = next(row for row in run.progress if row.get('validation_loss') is not None)
            assert validation['optimizer_steps'] == step and validation['validation_phrasing']['attack']
            assert validation['validation_pressure_mae'] is not None
            for name in ('component', 'time', 'curve', 'future_configuration', 'slide_geometry',
                         'hand_plan', 'hand_memory', 'levare_group', 'levare_recognition'):
                assert validation['validation_' + name + '_loss'] > 0., name

    run(family, root / 'uninterrupted', *checked, *initialize, '--max-steps', '2')
    uninterrupted = read(root / 'uninterrupted' / last)['model_state_dict']
    for name, value in uninterrupted.items():
        torch.testing.assert_close(weights[name], value, rtol=0, atol=0)

    # Changing the objective requires a new fine-tune.
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            run(family, root / 'wrong_scale', *checked, '--resume', str(first / last),
                '--levare-auxiliary-scale', '.5', '--max-steps', '2')
        except ValueError as exc:
            assert '辅助任务比重' in str(exc)
        else:
            raise AssertionError('resume silently changed the token-only objective')

    restored = root / 'restore_auxiliary'
    run(family, restored, *checked, '--init-checkpoint', str(resumed / inference),
        '--levare-auxiliary-scale', '.5', '--max-steps', '1')
    audit = read(restored / last)['supervision_audit']
    assert audit['levare_auxiliary_scale'] == audit['levare_demo_probability'] == .5
    assert audit['levare_losses']['levare_plan_loss'] > 0. and audit['levare_losses']['levare_group_loss'] > 0.
    for name in counters:
        assert audit[name] == parent['supervision_audit'][name] + 1


def check(root):
    import torch
    from maichart.composer_v2.checkpoint import inspect_payload, read, save, schema_for
    from maichart.composer_v2.train import parser, train
    from maichart.composer_v2.training_output import check_destination, weight_names

    shared = [
        '--manifest', str(fixture(root)), '--cache-dir', str(root / 'cache'),
        '--device', 'cpu', '--prepare-device', 'cpu', '--audio-backend', 'native',
        '--cpu-threads', '1', '--hand-label-workers', '1', '--difficulty-source', 'declared',
        '--d-model', '32', '--layers', '1', '--nhead', '4', '--dim-feedforward', '64',
        '--audio-layers', '1', '--song-layers', '1', '--max-tokens', '256', '--refresh-events', '4',
        '--batch-size', '1', '--grad-accumulation', '2', '--epochs', '2', '--warmup-steps', '0',
        '--log-interval', '1', '--checkpoint-interval-steps', '1', '--save-every', '1',
    ]

    def run(family, directory, *args):
        options = parser().parse_args([*shared, '--family', family, '--checkpoint-dir', str(directory), *args])
        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                state = train(options)
            run.progress = [json.loads(line.partition(' ')[2]) for line in log.getvalue().splitlines()
                            if line.startswith('composer_v2_progress ')]
            saves = [json.loads(line.partition(' ')[2]) for line in log.getvalue().splitlines()
                     if line.startswith('composer_v2_checkpoint ') and '"save_sec"' in line]
            published = [r['optimizer_steps'] for r in saves if r.get('stage') != 'epoch_snapshot']
            assert len(set(published)) == len(published)
            assert published == [r['optimizer_steps'] for r in run.progress if r['stage'] == 'saving']
            if options.validation_manifest and family == 'levare_v2':
                records = run.progress
                assert any(row.get('validation_levare_group_mass', 0) > 0 and
                           row['validation_group_starts']['all']['count'] > 0 and
                           0 <= row['validation_group_starts']['all']['before'] <= 1 and
                           0 <= row['validation_group_starts']['all']['after'] <= 1 and
                           0 <= row['validation_group_starts']['all']['history_before'] <= 1 and
                           0 <= row['validation_group_starts']['all']['history_after'] <= 1 and
                           sum(row['validation_group_choices']) >= row['validation_group_examples'] > 0 and
                           sum(d['hits'] for d in row['validation_group_relations'].values()) == row['validation_group_hits'] and
                           all(0 <= d['hits'] <= d['total'] for d in row['validation_group_relations'].values()) and
                           row['validation_levare_recognition_loss'] > 0 for row in records)
            return state
        except Exception:
            print(log.getvalue())
            raise

    v1, v2 = 'levare_v1', 'levare_v2'
    source = root / 'source'
    run(v1, source, '--max-steps', '1')
    parent = source / weight_names(v1)[2]
    assert inspect_payload(read(parent))['can_init']
    try:
        check_destination(source, 'fresh', None, v2)
    except ValueError:
        pass
    else:
        raise AssertionError('v2 would overwrite a v1 model directory')
    target = root / 'upgrade'
    last, best, inference = (target / name for name in weight_names(v2))
    interrupt = root / 'interrupted.pt'

    def capture_boundary(path, payload):
        save(path, payload)
        if path == last and payload['training_state']['optimizer_steps'] == 2:
            save(interrupt, payload)

    with patch('maichart.composer_v2.train.save', capture_boundary):
        run(v2, target, '--init-checkpoint', str(parent), '--lr', '0.000005', '--max-steps', '3')
    assert best.is_file()
    exported = read(inference)
    inspected = inspect_payload(exported)
    assert inspected['valid'] and not inspected['can_resume'], inspected['error']
    assert inspected['family'] == v2 and inspected['schema'] == schema_for(v2)
    assert inspected['config']['levare_parallel_sweeps'] is True
    assert inspected['generation_capabilities']['configuration_groups']
    assert inspected['training_capabilities']['levare_group_updates'] == 3
    assert inspected['config']['intensity_policy'] == 'rate_curve_enhanced_v1'
    assert inspected['training_contract']['slide_route_learning'] == 'route_mix_v1'
    assert inspected['training_contract']['levare']['group_policy'] == 'configuration_groups_v3'
    assert inspected['training_contract']['levare']['supervision_weights'] == 'single_chart_weight_v1'
    assert 'demonstrations' not in inspected['training_contract']['levare']
    assert inspected['config']['levare_author_context'] is True
    assert not inspected['config'].get('levare_preparation')
    assert not inspected['config'].get('levare_local_norm', False)
    assert exported['model_state_dict']['levare_group.author.weight'].count_nonzero() > 0
    assert inspected['parameter_audit']['levare_group_parameters'] > 0
    assert inspected['parameter_audit']['levare_group_base_lr'] == .0001
    assert inspected['supervision_audit']['levare_losses']['levare_group_mass'] > 0
    incomplete = dict(exported['model_state_dict'])
    incomplete.pop('levare_group.updates')
    assert not inspect_payload(dict(exported, model_state_dict=incomplete))['can_generate']
    state = run(v2, root / 'resume', '--resume', str(interrupt), '--lr', '0.000005', '--max-steps', '3')
    assert state['optimizer_steps'] == 3
    continued = read(root / 'resume' / last.name)
    assert inspect_payload(continued)['can_resume']
    assert int(continued['model_state_dict']['levare_group.updates']) == 3
    for name, value in exported['model_state_dict'].items():
        torch.testing.assert_close(value, continued['model_state_dict'][name], rtol=0, atol=0)
    # Recreate the immediately preceding v2 tensor contract. A v2 upgrade
    # must not raise the LR of the already trained group reader and writer.
    from maichart.levare.groups import AUTHOR_MODULES
    prefixes = tuple('levare_group.' + module + '.' for module in AUTHOR_MODULES)
    older = dict(exported['config'])
    older.pop('levare_author_context')
    original = {key: value for key, value in exported['model_state_dict'].items()
                if not key.startswith(prefixes)}
    contract = dict(exported['training_contract'])
    contract['levare'] = dict(contract['levare'], group_policy='configuration_groups_v2',
                               selection='levare_section_action_spans_v1')
    contract['levare'].pop('group_base_lr')
    prior = dict(exported, config=older, model_config=older, model_state_dict=original, training_contract=contract)
    assert inspect_payload(prior)['can_generate']
    legacy = root/'older_v2.pt'
    save(legacy, prior)
    # A token-only run must not start the reader's separate labelled
    # optimizer or introduce new, untrained branches into old checkpoints.
    for base, flag, error in ((parent, (), '首次升级'), (legacy, ('--levare-preparation', 'on'), '首次训练')):
        try:
            run(v2, root/'unsupported', '--init-checkpoint', str(base),
                '--levare-auxiliary-scale', '0', '--max-steps', '1', *flag)
        except ValueError as exc:
            assert error in str(exc), exc
        else:
            raise AssertionError('Allowed a supervised upgrade with all auxiliary training disabled')
    with patch('maichart.levare.group_data.LevareV2Dataset.reader_examples', side_effect=AssertionError):
        run(v2, root/'legacy_tokens', '--init-checkpoint', str(legacy),
            '--levare-auxiliary-scale', '0', '--max-steps', '1')
    preserved = read(root/'legacy_tokens'/last.name)
    assert inspect_payload(preserved)['can_resume']
    assert preserved['model_state_dict'].keys() == original.keys()
    upgrade = root/'upgrade_v2'
    run(v2, upgrade, '--init-checkpoint', str(legacy), '--lr', '0.000005', '--max-steps', '1')
    upgraded = read(upgrade / last.name)
    assert inspect_payload(upgraded)['can_resume']
    assert upgraded['training_contract']['levare']['author_base_lr'] == .0001
    assert 'group_base_lr' not in upgraded['training_contract']['levare']
    assert len(upgraded['optimizer_state_dict']['param_groups'][1]['params']) == sum(
        key.startswith(prefixes) for key in upgraded['model_state_dict'])
    resumed = run(v2, root/'resume_upgrade', '--resume', str(upgrade / last.name),
                  '--lr', '0.000005', '--max-steps', '2')
    assert resumed['optimizer_steps'] == 2
    fresh = root / 'fresh'
    run(v2, fresh, '--max-steps', '1', '--validation-manifest', str(fixture(root, holdout=True)),
        '--validation-max-batches', '1')
    assert inspect_payload(read(fresh / last.name))['can_resume']
    fresh_export = read(fresh / last.name)
    assert fresh_export['config']['levare_local_norm']
    assert fresh_export['config']['levare_preparation']
    assert fresh_export['training_contract']['levare']['group_policy'] == 'configuration_groups_v4'
    assert inspect_payload(fresh_export)['generation_capabilities']['levare_preparation']
    checks = [r for r in run.progress if r.get('validation_pressure_mae') is not None]
    assert checks
    assert all(row['validation_component_loss'] > 0. for row in checks)
    latest = fresh_export['training_state']['last_fixed_validation']
    assert latest['optimizer_steps'] == 1 and latest['component_loss'] == checks[-1]['validation_component_loss']
    assert any(row.get('levare_demo_probability') == .5 for row in run.progress)
    for row in checks:
        assert row['validation_pressure_prior_mae'] is not None
        if row['validation_pressure_direction'] is not None:
            parts = [row['validation_pressure_' + field] for field in ('direction', 'flat', 'opposite')]
            assert abs(sum(parts) - 1.) < 1.e-5
    from maichart.composer_v2.intensity import main as predict_curve
    with contextlib.redirect_stdout(io.StringIO()):
        curve = predict_curve(['--checkpoint', str(fresh / inference.name), '--family', v2,
            '--audio', str(root / 'holdout.wav'), '--bpm', '120', '--first', '0',
            '--cache-dir', str(root / 'cache'), '--device', 'cpu', '--cpu-threads', '1',
            '--output', str(root / 'pressure_preview.json')])
    assert curve['points'] and curve['model_family'] == v2
    prep = root/'add_preparation'
    run(v2, prep, '--init-checkpoint', str(inference), '--levare-preparation', 'on',
        '--lr', '0.000005', '--max-steps', '2')
    added = read(prep / last.name)
    assert inspect_payload(added)['can_resume']
    assert added['training_contract']['levare']['preparation_base_lr'] == .0001
    assert added['supervision_audit']['levare_preparation_updates'] == 2
    bad_weights = dict(added['model_state_dict'])
    del bad_weights['levare_group.preparation.translate.weight']
    assert not inspect_payload(dict(added, model_state_dict=bad_weights))['can_generate']
    bad_contract = dict(added['training_contract'])
    bad_contract['levare'] = dict(bad_contract['levare'], pressure_teacher='future_version')
    assert not inspect_payload(dict(added, training_contract=bad_contract))['valid']
    run(v2, root/'continued_prep', '--resume', str(prep / last.name), '--lr', '0.000005', '--max-steps', '3')
    continued = read(root/'continued_prep'/last.name)
    assert continued['supervision_audit']['levare_preparation_updates'] == 3
    # A silent fixture cannot supply a musical contrast. Register the new
    # path on explicit opt-in without claiming any learned influence.
    echo = root / 'add_reprise'
    run(v2, echo, '--init-checkpoint', str(fresh / inference.name), '--levare-reprise', 'on',
        '--levare-phrasing', 'on', '--lr', '0.00001', '--max-steps', '1',
        '--validation-manifest', str(root / 'holdout.json'), '--validation-max-batches', '1')
    migrated = read(echo / last.name)
    for key in ('reprise_base_lr', 'phrasing_base_lr'):
        assert migrated['training_contract']['levare'][key] == .0002
        assert migrated['parameter_audit']['levare_' + key] == .0002
    inspected = inspect_payload(migrated)
    assert inspected['can_resume'] and inspected['training_capabilities']['levare_reprise']
    assert inspected['generation_capabilities']['levare_phrasing']
    assert any(r.get('validation_phrasing', {}).get('attack') and r.get('validation_reprise_count')
               for r in run.progress)
    assert not inspected['generation_capabilities']['levare_reprise']
    bad_weights = dict(migrated['model_state_dict'])
    del bad_weights['levare_group.reprise.slopes']
    assert not inspect_payload(dict(migrated, model_state_dict=bad_weights))['valid']
    bad_contract = dict(migrated['training_contract'])
    bad_contract['levare'] = dict(bad_contract['levare'], reprise='future_version')
    assert not inspect_payload(dict(migrated, training_contract=bad_contract))['valid']
    run(v2, root/'continued_reprise', '--resume', str(echo / last.name), '--validation-max-batches', '1',
        '--validation-manifest', str(root / 'holdout.json'), '--lr', '0.00001', '--max-steps', '2')
    restored = read(root/'continued_reprise'/last.name)
    assert restored['config']['levare_reprise']
    assert restored['training_contract']['levare'] == migrated['training_contract']['levare']
    # Upgrade only the relative motion from the earlier role-only branch.
    motion = root / 'add_motion'
    run(v2, motion, '--init-checkpoint', str(echo / inference.name), '--levare-reprise', 'motion',
        '--lr', '0.00001', '--max-steps', '1',
        '--validation-manifest', str(root / 'holdout.json'), '--validation-max-batches', '1')
    linked = read(motion / last.name)
    assert linked['config']['levare_motion_reprise']
    assert linked['training_contract']['levare']['motion_reprise_base_lr'] == .0002
    assert 'reprise_base_lr' not in linked['training_contract']['levare']
    assert inspect_payload(linked)['can_resume']
    assert not inspect_payload(linked)['generation_capabilities']['levare_motion_reprise']
    assert any(r.get('validation_motion_reprise_count', 0) > 0 for r in run.progress)
    run(v2, root/'restore_motion', '--resume', str(motion / last.name), '--validation-max-batches', '1',
        '--validation-manifest', str(root / 'holdout.json'), '--lr', '0.00001', '--max-steps', '2')
    assert read(root/'restore_motion'/last.name)['training_contract']['levare'] == linked['training_contract']['levare']
    # Lightweight reader can be learned without the dense acoustic networks.
    lite = root / 'add_rhythm'
    run(v2, lite, '--init-checkpoint', str(fresh / inference.name), '--levare-reprise', 'rhythm',
        '--lr', '0.00001', '--max-steps', '1')
    light = read(lite/last.name)
    assert light['config']['levare_response'] and not light['config'].get('levare_interval')
    assert not light['config'].get('levare_phrasing')
    assert light['training_contract']['levare']['response_base_lr'] == .0002
    assert inspect_payload(light)['training_capabilities']['levare_time_reprise']
    assert not inspect_payload(light)['generation_capabilities']['levare_time_reprise']
    bad = dict(light['model_state_dict'])
    del bad['levare_group.response.gain']
    assert not inspect_payload(dict(light, model_state_dict=bad))['valid']
    run(v2, root/'restore_rhythm', '--resume', str(lite/last.name), '--lr', '0.00001', '--max-steps', '2')
    assert read(root/'restore_rhythm'/last.name)['training_contract']['levare'] == light['training_contract']['levare']
    run(v2, root/'more_rhythm', '--init-checkpoint', str(lite/inference.name), '--levare-reprise', 'full',
        '--levare-phrasing', 'interval', '--lr', '0.00001', '--max-steps', '1')
    enhanced = read(root/'more_rhythm'/last.name)
    assert enhanced['training_contract']['levare']['motion_reprise_base_lr'] == .0002
    assert 'response_base_lr' not in enhanced['training_contract']['levare']
    assert inspect_payload(enhanced)['can_resume']
    pairs = root/'with_partners'
    run(v2, pairs, '--init-checkpoint', str(root/'more_rhythm'/inference.name), '--levare-reprise', 'paired',
        '--lr', '0.00001', '--max-steps', '1')
    added = read(pairs/last.name)
    assert added['config']['levare_partner'] and inspect_payload(added)['can_resume']
    assert added['training_contract']['levare']['partner_base_lr'] == .0002
    assert added['training_contract']['levare']['alignment_base_lr'] == .0002
    assert added['config']['levare_alignment']
    assert 'response_base_lr' not in added['training_contract']['levare']
    assert not inspect_payload(added)['generation_capabilities']['levare_partner']
    bad = dict(added['model_state_dict'])
    bad['levare_group.partner.gain'] = torch.tensor(float('nan'))
    assert not inspect_payload(dict(added, model_state_dict=bad))['valid']
    run(v2, root/'restore_pairs', '--resume', str(pairs/last.name), '--lr', '0.00001', '--max-steps', '2')
    reloaded = read(root/'restore_pairs'/last.name)
    assert reloaded['training_contract']['levare'] == added['training_contract']['levare']
    # Upgrade exactly one component, leaving older music modules and the
    # external event vocabulary intact. Resume reuses that same LR split.
    interval = root/'add_interval'
    run(v2, interval, '--init-checkpoint', str(motion / inference.name), '--levare-phrasing', 'interval',
        '--lr', '0.00001', '--max-steps', '1',
        '--validation-manifest', str(root / 'holdout.json'), '--validation-max-batches', '1')
    timed = read(interval/last.name)
    assert timed['config']['levare_interval'] and timed['config']['levare_motion_reprise']
    assert timed['training_contract']['levare']['interval_base_lr'] == .0002
    assert timed['config']['levare_response']
    # A joint checkpoint without an explicit response switch has the same
    # gain and optimizer layout. Check that more than one resume works.
    from copy import deepcopy
    previous = deepcopy(timed)
    for key in ('model_config', 'config'):
        previous[key].pop('levare_response', None)
    del previous['training_contract']['levare']['response_base_lr']
    assert inspect_payload(previous)['can_resume']
    legacy = root/'prior_interval'
    legacy.mkdir()
    torch.save(previous, legacy/last.name)
    run(v2, root/'upgrade_prior', '--resume', str(legacy/last.name), '--validation-max-batches', '1',
        '--validation-manifest', str(root/'holdout.json'), '--lr', '0.00001', '--max-steps', '2')
    run(v2, root/'resume_prior', '--resume', str(root/'upgrade_prior'/last.name), '--validation-max-batches', '1',
        '--validation-manifest', str(root/'holdout.json'), '--lr', '0.00001', '--max-steps', '3')
    assert read(root/'resume_prior'/last.name)['training_contract']['levare'] == timed['training_contract']['levare']
    assert 'phrasing_base_lr' not in timed['training_contract']['levare']
    assert inspect_payload(timed)['can_resume']
    assert any(r.get('validation_interval', {}).get('weight', 0) > 0 for r in run.progress)
    assert any(r.get('validation_time_reprise', {}).get('phases', 0) > 0 for r in run.progress)
    assert all(not r.get('validation_time_reprise', {}).get('phase_support', 0) for r in run.progress)
    bad_weights = dict(timed['model_state_dict'])
    del bad_weights['levare_group.interval.query.0.weight']
    assert not inspect_payload(dict(timed, model_state_dict=bad_weights))['valid']
    bad_contract = dict(timed['training_contract'])
    bad_contract['levare'] = dict(bad_contract['levare'], interval='unknown')
    assert not inspect_payload(dict(timed, training_contract=bad_contract))['valid']
    run(v2, root/'restore_interval', '--resume', str(interval/last.name), '--validation-max-batches', '1',
        '--validation-manifest', str(root/'holdout.json'), '--lr', '0.00001', '--max-steps', '2')
    assert read(root/'restore_interval'/last.name)['training_contract']['levare'] == timed['training_contract']['levare']
    assert fresh_export['training_contract']['levare']['local_audio_normalization'] == 'layer_norm_v1'
    mismatched = dict(fresh_export['config'], levare_local_norm=False)
    assert not inspect_payload(dict(fresh_export, config=mismatched, model_config=mismatched))['valid']
    assert (fresh / last.name).read_bytes() == (fresh / best.name).read_bytes()
    assert not (fresh / last.name).samefile(fresh / best.name)
    checked = ('--validation-manifest', str(root / 'holdout.json'), '--validation-max-batches', '1')
    from maichart.composer_v2.evaluate import main as evaluate
    grading = ['teacher-forced', '--checkpoint', str(fresh / inference.name),
               '--manifest', str(root / 'holdout.json'), '--cache-dir', str(root / 'cache'),
               '--timing-rollouts', '0', '--cpu-threads', '1', '--max-batches', '1']
    ordinary = evaluate([*grading, '--output', str(root / 'ordinary.json')])
    paired = evaluate([*grading, '--levare-finetune-probe', '--output', str(root / 'paired.json')])
    assert ordinary['metrics'] == paired['metrics']
    probe = paired['levare_finetune_probe']
    assert probe['windows'] == probe['recordings'] == 1
    assert probe['metrics']['layout']['mass'] > 0 and probe['metrics']['pad']['mass'] > 0
    assert 0. <= probe['metrics']['layout']['top1'] <= 1.
    assert 0. < probe['metrics']['pad']['mean_top_probability'] <= 1.
    assert abs(probe['metrics']['time']['benefit']) < 1.e-7
    # A new job controls both demonstrations without dropping their losses.
    # A resume inherits the chosen policy even when the switch is omitted.
    opted_out = root / 'no_demos'
    run(v2, opted_out, *checked, '--init-checkpoint', str(fresh / inference.name),
        '--levare-demonstrations', 'off', '--levare-auxiliary-scale', '.25', '--max-steps', '1')
    no_demo = read(opted_out / last.name)
    assert no_demo['training_contract']['levare']['demonstrations'] == 'off'
    assert no_demo['supervision_audit']['levare_demo_probability'] == 0.
    assert no_demo['training_contract']['levare']['auxiliary_scale'] == .25
    point = next(r for r in run.progress if r.get('full_strength_objective_loss') is not None)
    assert abs(point['objective_loss'] - (.75 * point['loss'] + .25 * point['full_strength_objective_loss'])) < 1.e-5
    assert no_demo['supervision_audit']['levare_losses']['levare_group_loss'] > 0.
    run(v2, root/'resume_no_demos', *checked, '--resume', str(opted_out / last.name), '--max-steps', '2')
    assert read(root/'resume_no_demos'/last.name)['training_contract']['levare']['demonstrations'] == 'off'
    assert read(root/'resume_no_demos'/last.name)['training_contract']['levare']['auxiliary_scale'] == .25
    # The new loss is strictly a training policy. It must not add weights,
    # change the inference contract or silently change an existing run.
    from maichart.levare.family import TRANSITION_POLICY
    trans = root / 'transitions'
    both = ('--init-checkpoint', str(fresh / inference.name), '--levare-auxiliary-scale', '.25',
            '--levare-transitions', 'on')
    run(v2, trans, *checked, *both, '--max-steps', '1')
    first_turn = read(trans / last.name)
    assert first_turn['training_contract']['levare']['transitions'] == TRANSITION_POLICY
    assert first_turn['training_contract']['levare']['demonstrations'] == 'off'
    assert first_turn['model_state_dict'].keys() == no_demo['model_state_dict'].keys()
    assert inspect_payload(read(trans / inference.name))['can_generate']
    checked_turn = next(v for v in run.progress if v.get('validation_transition_candidates'))
    change = checked_turn['validation_continuity']['kind_changed']
    alternatives = checked_turn['validation_transition_candidates']
    assert alternatives['changes'] == change['count']
    assert alternatives['misses'] == change['count'] - change['hits']
    assert alternatives['same_kind'] + alternatives['recoverable'] <= alternatives['misses']
    assert set(first_turn['supervision_audit']['levare_transition_counts']) == {'kept', 'changed', 'pairs'}
    run(v2, root/'resume_transitions', *checked, '--resume', str(trans / last.name), '--max-steps', '2')
    continued_turn = read(root/'resume_transitions'/last.name)
    assert continued_turn['training_contract']['levare']['transitions'] == TRANSITION_POLICY
    assert continued_turn['supervision_audit']['levare_demo_probability'] == 0.
    assert 'levare_transition_loss' in continued_turn['supervision_audit']['levare_losses']
    run(v2, root/'full_transitions', *checked, *both, '--max-steps', '2')
    plain_turn = read(root/'full_transitions'/last.name)
    for key, value in plain_turn['model_state_dict'].items():
        torch.testing.assert_close(value, continued_turn['model_state_dict'][key], rtol=0, atol=0)
    for origin, request in ((trans, 'off'), (opted_out, 'on')):
        try:
            run(v2, root/'invalid_transitions', *checked, '--resume', str(origin / last.name),
                '--levare-transitions', request, '--max-steps', '2')
        except ValueError as exc:
            assert '配置转折' in str(exc), exc
        else:
            raise AssertionError('Resume changed the transition objective')
    run(v2, root/'fresh_turn', *checked, '--levare-transitions', 'on', '--max-steps', '2',
        '--training-window-events', '10')
    from_scratch = read(root/'fresh_turn'/last.name)
    assert from_scratch['supervision_audit']['levare_transition_counts']['pairs'] > 0
    assert from_scratch['supervision_audit']['levare_losses']['levare_transition_loss'] > 0
    assert from_scratch['training_contract']['levare']['demonstrations'] == 'off'
    check_token_only(root, run, echo / inference.name, checked)
    # Old jobs had neither field. Never switch them to a new objective on resume.
    previous_contract = read(fresh / last.name)
    previous_contract['training_contract']['levare'].pop('supervision_weights')
    previous_contract['args'].pop('levare_demonstrations', None)
    previous_contract['args'].pop('levare_auxiliary_scale', None)
    original = root / 'before_weights' / last.name
    original.parent.mkdir()
    save(original, previous_contract)
    run(v2, root/'resume_before_weights', *checked, '--resume', str(original), '--max-steps', '2')
    assert 'supervision_weights' not in read(root/'resume_before_weights'/last.name)['training_contract']['levare']
    mid = root / 'first_save.pt'
    def capture_first(path, payload):
        save(path, payload)
        if path.name == last.name and payload['training_state']['optimizer_steps'] == 1:
            save(mid, payload)

    for cadence in (0, 2):
        path = root / f'every_{cadence}'
        with patch('maichart.composer_v2.train.save', capture_first):
            run(v2, path, *checked, '--validation-every-saves', str(cadence), '--epochs', '1')
        checks = [r['optimizer_steps'] for r in run.progress if r['stage'] == 'checkpoint_validation']
        steps = [r['optimizer_steps'] for r in run.progress if r['stage'] == 'saving']
        assert checks == (steps[1:-1:2] if cadence else [])
        assert any(r['stage'] == 'epoch_complete' and r['validation_loss'] is not None for r in run.progress)
    a, b = (read(root / f'every_{n}' / inference.name) for n in (0, 2))
    for key, value in a['model_state_dict'].items():
        torch.testing.assert_close(value, b['model_state_dict'][key], rtol=0, atol=0)
    run(v2, root / 'continue_every_2', *checked, '--resume', str(mid), '--epochs', '1')
    assert [r['optimizer_steps'] for r in run.progress if r['stage'] == 'checkpoint_validation'] == checks
    actual = read(root / 'continue_every_2' / inference.name)
    assert actual['training_contract']['validation_every_saves'] == 2
    for key, value in b['model_state_dict'].items():
        torch.testing.assert_close(value, actual['model_state_dict'][key], rtol=0, atol=0)
    print('PASS: Levare v2 fresh, v1 migration, inference, token-only fine-tuning, resume and group validation on CPU')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        check(Path(sys.argv[1]))
    else:
        # Let the child release all memory-mapped files before Windows removes the fixture.
        with tempfile.TemporaryDirectory(prefix='levare_v2_contract_') as directory:
            subprocess.run([sys.executable, __file__, directory], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'))
