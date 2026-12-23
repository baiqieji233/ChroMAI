"""Check workbench dispatch, resource estimates and strict-inner options without running a job."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from maichart.composer_v2 import generate, train
from maichart.composer_v2.model import build_model
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.webui import composer_v2_api as api
from maichart.webui import generation_queue


def check_progress():
    from maichart.webui.server import TaskState, _update_composer_progress
    task = TaskState("check", "composer_v2_train")
    for phase, label in [("epoch_complete", "等待保存"), ("saving", "正在保存"), ("checkpoint", "已保存")]:
        prefix = "composer_v2_checkpoint" if phase == "checkpoint" else "composer_v2_progress"
        _update_composer_progress(task, prefix + " " + json.dumps(dict(stage=phase, epoch=1, optimizer_steps=32)))
        assert label in task.message, task.message
    from maichart.composer_v2 import batch_generate
    report = dict(charts=[], completed=0, failed=0)
    with patch.object(batch_generate, "_write"), patch.object(batch_generate, "_emit"):
        for i, strict in enumerate([dict(confirmed=1, uncertain=2), dict(status="failed"),
                                    dict(confirmed=0, uncertain=2)]):
            row = dict(index=i, status="completed", strict_inner=dict(mode="report", **strict))
            batch_generate._record(report, row, None)
    assert report["strict_inner"] == dict(mode="report", checked=2, failed=1, confirmed=1, uncertain=4)


def check_token_only(root, settings, inspection, parent, handler, runtime):
    from maichart.webui import server
    from maichart.webui.training_source_preview import inspect_training_sources

    manifest = Path(settings["manifest"])
    chart, audio = root / "maidata.txt", root / "track.mp3"
    chart.touch()
    audio.touch()
    roles = [str(root / "actions.json")]
    manifest.write_text(json.dumps(dict(schema="maichart-training-manifest-v1", mechanics_manifests=roles,
        songs=[dict(maidata_path=str(chart), audio_path=str(audio), difficulties=[
            dict(difficulty_index=5, level="13", learning_role="mechanics"),
            dict(difficulty_index=6, level="13")])])), encoding="utf8")
    base = dict(settings, init_checkpoint=str(parent), checkpoint_dir=str(root / "zero"), mode="finetune",
                levare_preferences=str(root / "removed.jsonl"), levare_auxiliary_scale="0")
    for scope in ("all", "music_reading"):
        for mode in ("finetune", "resume"):
            payload = dict(base, mode=mode)
            if mode == "resume":
                inspection["training_contract"] = dict(finetune_scope=scope,
                    levare=dict(auxiliary_scale=0., demonstrations="off"))
                del payload["levare_auxiliary_scale"]
            else:
                inspection["training_contract"] = {}
                payload["finetune_scope"] = scope
            api.start_train(handler, payload, runtime=runtime)
            task, command = runtime._run_subprocess_task.call_args.args[:2]
            cli = train.parser().parse_args(command[2:])
            effective = task.result["effective_settings"]
            assert cli.levare_auxiliary_scale == effective["levare_auxiliary_scale"] == 0
            assert cli.levare_demonstrations == effective["levare_demonstrations"] == "off"
            assert cli.levare_preferences is None and "levare_preferences" not in effective
            assert effective["finetune_scope"] == scope
            assert effective["skipped_mechanics_manifests"] == roles
            assert effective["hand_plan_policy"] == "contact_memory_v2"
            assert effective["levare_preparation"] == "on"
            api.estimate_resources(handler, dict(payload, model_config=inspection["model_config"],
                vocab_size=inspection["vocab_size"], training_contract=inspection["training_contract"],
                prepare_device="cpu"))
            memory = handler._json_response.call_args.args[0]["memory"]
            assert not memory["levare_edit_peak"] and not memory["levare_preference_peak"]
            *_, preview = inspect_training_sources(dict(payload, training_source_preview=payload), server)
            assert [item["slot"] for item in preview["included"]] == [6]
            assert [(item["slot"], item["reason"]) for item in preview["held_out"]] == [(5, "mechanics_skipped")]
    with TestCase().assertRaisesRegex(ValueError, "断点续训须沿用检查点的辅助任务比重"):
        api.start_train(handler, dict(base, mode="resume", levare_auxiliary_scale=1), runtime=runtime)
    inspection["training_contract"] = {}
    for overrides in [dict(mode="fresh"), dict(finetune_scope="levare_selection"), dict(mode="resume")]:
        with TestCase().assertRaisesRegex(ValueError, "辅助任务比重"):
            api.start_train(handler, dict(base, **overrides), runtime=runtime)
    with TestCase().assertRaisesRegex(ValueError, "真人候选对照文件"):
        api.start_train(handler, dict(base, levare_auxiliary_scale=.5), runtime=runtime)


def check(root):
    manifest = root / "manifest.json"
    manifest.write_text("{}", encoding="utf8")
    parent = root / "levare_v1_inference.pt"
    parent.touch()
    handler = Mock()
    runtime = Mock()
    runtime._prepare_training_sources.side_effect = lambda payload: (payload, None)
    runtime._create_task.side_effect = lambda *args, **kwargs: SimpleNamespace(task_id="check", result={})
    settings = dict(model_family="levare_v2", manifest=str(manifest), validation_source="off",
                    d_model=32, nhead=4, layers=3, dim_feedforward=96, device="cpu")
    config, _, parameters, trainable = api._estimate_model(settings, "fresh")
    codec = StreamCodec.fit((), ticks_per_beat=config.ticks_per_beat)
    model = build_model(config, codec)
    assert parameters == trainable == sum(p.numel() for p in model.parameters())
    assert config.family == "levare_v2" and config.intensity_policy == "rate_curve_enhanced_v1"
    assert config.levare_parallel_sweeps
    assert config.levare_author_context
    assert config.levare_preparation
    assert not config.levare_reprise
    echo, _, size, _ = api._estimate_model(dict(settings, levare_reprise='on'), 'fresh')
    assert echo.levare_reprise and size == parameters + 32
    turn, _, size, _ = api._estimate_model(dict(settings, levare_reprise='motion'), 'fresh')
    assert turn.levare_reprise and turn.levare_motion_reprise and size == parameters + 33
    for option, delta in [('rhythm', 36), ('full', 37), ('paired', 39)]:
        cfg, _, size, _ = api._estimate_model(dict(settings, levare_reprise=option), 'fresh')
        assert cfg.levare_reprise and cfg.levare_response and not cfg.levare_phrasing
        assert cfg.levare_motion_reprise == (option != 'rhythm') and size == parameters + delta
        assert cfg.levare_partner == cfg.levare_alignment == (option == 'paired')
    pulse, _, size, _ = api._estimate_model(dict(settings, levare_phrasing='on', levare_reprise='on'), 'fresh')
    assert pulse.levare_phrasing and pulse.levare_reprise
    assert size == sum(p.numel() for p in build_model(pulse, codec).parameters())
    distance, _, size, _ = api._estimate_model(dict(settings, levare_phrasing='interval'), 'fresh')
    assert distance.levare_interval and distance.levare_phrasing and not distance.levare_reprise
    assert size == sum(p.numel() for p in build_model(distance, codec).parameters())
    assert not api._estimate_model(dict(settings, levare_preparation='off'), "fresh")[0].levare_preparation
    assert config.levare_local_norm
    old = dict(config.to_dict(), family="levare_v1", intensity_policy="rate_curve_v1")
    old.pop("levare_parallel_sweeps")
    old.pop("levare_author_context")
    old.pop("levare_local_norm")
    old.pop("levare_preparation")
    inspection = dict(valid=True, model_family="levare_v1", can_init=True, can_resume=True,
                      model_config=old, vocab_size=codec.vocab_size)
    with patch.object(api, "inspection", side_effect=lambda _: dict(inspection)):
        assert not api._inspect_for_family(parent, "levare_v2", mode="resume")["valid"]
        assert not api._inspect_for_family(parent, "levare_v2", mode="generate")["valid"]
        for mode in ("fresh", "finetune"):
            payload = dict(settings, mode=mode, checkpoint_dir=str(root / mode))
            cadence = 0 if mode == "fresh" else 3
            payload["validation_every_saves"] = cadence
            if mode == "finetune":
                payload.update(init_checkpoint=str(parent), model_config=old, vocab_size=codec.vocab_size)
                assert not api._estimate_model(payload, mode)[0].levare_preparation
                payload["levare_preparation"] = "on"
                assert api._estimate_model(payload, mode)[2] == parameters
                assert not api._estimate_model(payload, mode)[0].levare_local_norm
                payload['levare_reprise'] = 'motion'
                payload['levare_phrasing'] = 'interval'
                payload['levare_demonstrations'] = 'off'
                payload['levare_auxiliary_scale'] = '0.25'
            api.start_train(handler, payload, runtime=runtime)
            args, kwargs = runtime._run_subprocess_task.call_args
            cli = train.parser().parse_args(args[1][2:])
            assert cli.validation_every_saves == cadence
            assert cli.levare_preparation == ('on' if mode == 'finetune' else 'auto')
            assert cli.levare_reprise == ('motion' if mode == 'finetune' else 'auto')
            assert cli.levare_phrasing == ('interval' if mode == 'finetune' else 'auto')
            assert cli.levare_demonstrations == ('off' if mode == 'finetune' else 'auto')
            assert cli.levare_auxiliary_scale == (.25 if mode == 'finetune' else None)
            assert args[0].result['effective_settings']['levare_auxiliary_scale'] == (.25 if mode == 'finetune' else 1.)
            assert args[0].result['effective_settings']['levare_demonstrations'] == cli.levare_demonstrations
            assert args[0].result["effective_settings"]["levare_phrasing"] == ('interval' if mode == 'finetune' else 'off')
            assert args[0].result["effective_settings"]["levare_reprise"] == ('motion' if mode == 'finetune' else 'off')
            assert args[0].result["effective_settings"]["levare_preparation"] == 'on'
            assert cli.family == "levare_v2" and cli.timing_recovery == "off"
            assert cli.slide_route_learning == "route_mix_v1" and cli.intensity_curve == config.intensity_policy
            assert cli.hand_plan_policy == config.hand_plan_policy == "contact_memory_v2"
            assert kwargs["result_paths"][0].name == "levare_v2_last.pt"
            api.start_train(handler, dict(payload, levare_transitions="on", levare_demonstrations="auto"),
                            runtime=runtime)
            task, command = runtime._run_subprocess_task.call_args.args[:2]
            cli = train.parser().parse_args(command[2:])
            assert cli.levare_transitions == task.result["effective_settings"]["levare_transitions"] == "on"
            assert cli.levare_demonstrations == "off"

    source = root / "audio.wav"
    source.touch()
    modes = ("off", "report", "enforce")
    inspection.update(model_family="levare_v2", model_config=config.to_dict(), sequence_policy=config.sequence_policy)
    with patch.object(api, "inspection", return_value=inspection):
        inspection["args"] = {"manifest": str(manifest)}
        for stored in (None, 0, 3):
            inspection["training_contract"] = {} if stored is None else {"validation_every_saves": stored}
            payload = dict(settings, mode="resume", init_checkpoint=str(parent),
                           checkpoint_dir=str(root / "resume"), validation_every_saves=10)
            api.start_train(handler, payload, runtime=runtime)
            task, command = runtime._run_subprocess_task.call_args.args[:2]
            assert "--validation-every-saves" not in command
            assert task.result["effective_settings"]["validation_every_saves"] == (1 if stored is None else stored)
        check_token_only(root, settings, inspection, parent, handler, runtime)
        from maichart.levare.family import TRANSITION_POLICY
        inspection["training_contract"] = dict(finetune_scope="all", levare=dict(
            transitions=TRANSITION_POLICY, demonstrations="off", auxiliary_scale=.25))
        api.start_train(handler, dict(settings, mode="resume", init_checkpoint=str(parent),
                        checkpoint_dir=str(root/"resume_turn")), runtime=runtime)
        task, command = runtime._run_subprocess_task.call_args.args[:2]
        cli = train.parser().parse_args(command[2:])
        assert cli.levare_transitions == "on" and cli.levare_demonstrations == "off"
        options = dict(model_family="levare_v2", audio=str(source), checkpoint=str(parent))
        songs = [dict(id=mode, settings=dict(options, strict_inner=mode)) for mode in (*modes, "invalid")]
        rows, commands = generation_queue._prepare(dict(songs=songs), runtime)
        assert rows[-1]["status"] == "invalid" and len(commands) == len(modes)
        for mode, (args, effective, _) in zip(modes, commands, strict=True):
            cli = generate.parser().parse_args(args[2:])
            assert cli.family == "levare_v2" and cli.song_package
            assert cli.strict_inner == effective["strict_inner"] == mode
            assert not cli.levare_pace_review
        inspection['generation_capabilities'] = {'levare_pace_review': True}
        entries = [dict(id=str(j), settings=dict(options, **patches)) for j, patches in enumerate((
            dict(levare_pace_review=True), dict(levare_pace_review='yes'),
            dict(levare_pace_review=True, intent_mode='off')))]
        rows, commands = generation_queue._prepare(dict(songs=entries), runtime)
        assert len(commands) == 1 and [r['status'] for r in rows[1:]] == ['invalid', 'invalid']
        args, effective, _ = commands[0]
        assert generate.parser().parse_args(args[2:]).levare_pace_review
        assert effective['levare_pace_review'] is True
        inspection['generation_capabilities'] = {}
        rows, commands = generation_queue._prepare(dict(songs=entries[:1]), runtime)
        assert not commands and rows[0]['status'] == 'invalid'


if __name__ == "__main__":
    check_progress()
    with TemporaryDirectory() as directory:
        check(Path(directory))
    print("Levare v2 WebUI defaults, migration, sizing and generation options passed")
