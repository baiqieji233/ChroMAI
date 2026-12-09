"""Check workbench dispatch, resource estimates and strict-inner options without running a job."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from maichart.composer_v2 import generate, train
from maichart.composer_v2.model import build_model
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.webui import composer_v2_api as api
from maichart.webui import generation_queue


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
    old = dict(config.to_dict(), family="levare_v1", intensity_policy="rate_curve_v1")
    inspection = dict(valid=True, model_family="levare_v1", can_init=True, can_resume=True,
                      model_config=old, vocab_size=codec.vocab_size)
    with patch.object(api, "inspection", side_effect=lambda _: dict(inspection)):
        assert not api._inspect_for_family(parent, "levare_v2", mode="resume")["valid"]
        assert not api._inspect_for_family(parent, "levare_v2", mode="generate")["valid"]
        for mode in ("fresh", "finetune"):
            payload = dict(settings, mode=mode, checkpoint_dir=str(root / mode))
            if mode == "finetune":
                payload.update(init_checkpoint=str(parent), model_config=old, vocab_size=codec.vocab_size)
                assert api._estimate_model(payload, mode)[2] == parameters
            api.start_train(handler, payload, runtime=runtime)
            args, kwargs = runtime._run_subprocess_task.call_args
            cli = train.parser().parse_args(args[1][2:])
            assert cli.family == "levare_v2" and cli.timing_recovery == "off"
            assert cli.slide_route_learning == "route_mix_v1" and cli.intensity_curve == config.intensity_policy
            assert cli.hand_plan_policy == config.hand_plan_policy == "contact_memory_v2"
            assert kwargs["result_paths"][0].name == "levare_v2_last.pt"

    source = root / "audio.wav"
    source.touch()
    modes = ("off", "report", "enforce")
    inspection.update(model_family="levare_v2", model_config=config.to_dict(), sequence_policy=config.sequence_policy)
    with patch.object(api, "inspection", return_value=inspection):
        options = dict(model_family="levare_v2", audio=str(source), checkpoint=str(parent))
        songs = [dict(id=mode, settings=dict(options, strict_inner=mode)) for mode in (*modes, "invalid")]
        rows, commands = generation_queue._prepare(dict(songs=songs), runtime)
        assert rows[-1]["status"] == "invalid" and len(commands) == len(modes)
        for mode, (args, effective, _) in zip(modes, commands, strict=True):
            cli = generate.parser().parse_args(args[2:])
            assert cli.family == "levare_v2" and cli.song_package
            assert cli.strict_inner == effective["strict_inner"] == mode


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
    print("Levare v2 WebUI defaults, migration, sizing and generation options passed")
