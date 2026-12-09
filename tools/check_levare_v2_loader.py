"""CPU-only regression for bounded summaries, local writing and deferred frames."""
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from maichart.composer_v2 import local_writing
from maichart.composer_v2.audio import AudioFeatures
from maichart.composer_v2.batching import FullInputBatchSampler, sorting_source
from maichart.composer_v2.data import (
    AUDIO_LOCAL_BATCH_ORDER, ComposerV2Song, SUMMARY_CACHE_SONGS,
    _TrainingSummary, _beats_at_seconds,
)
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.composer_v2.stream_data import collate_stream
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare.group_data import LevareV2Dataset
from maichart.tempo_clock import TempoClock


def check_summary():
    # Use synthetic features, not recordings. Multiple difficulties may have
    # different clocks but must share the same immutable recording.
    store = OrderedDict()
    calls = []
    def load(count):
        assert count == 160
        calls.append(count)
        return dict(times_sec=np.arange(150, dtype=np.float32),
                    semantic=np.full((150, 1024), 1.75, np.float32))
    first = TempoClock([EventTempo(0, 180.)], 0.)
    other = TempoClock([EventTempo(0, 120.)], .125)
    sources = [SimpleNamespace(directory=i, summary=load) for i in range(160)]
    views = [_TrainingSummary(source, first, store) for source in sources]
    second = _TrainingSummary(sources[0], other, store)
    tensor = torch.as_tensor(views[0]['semantic'])
    assert second['semantic'] is views[0]['semantic']
    assert not np.array_equal(second['beats'], views[0]['beats'])
    for view in views:
        np.testing.assert_array_equal(view['beats'], _beats_at_seconds(first, view['times_sec']))
    assert len(store) == SUMMARY_CACHE_SONGS and len(calls) == len(sources)
    assert 0 not in store
    # Eviction may not invalidate a tensor owned by an already prepared batch.
    torch.testing.assert_close(tensor, torch.as_tensor(dict(views[0])['semantic']), atol=0, rtol=0)
    assert len(calls) == len(sources) + 1


class Windows(LevareV2Dataset):
    def __init__(self):
        seconds = np.arange(2400) / 100.
        rng = np.random.default_rng(73)
        self.clock = TempoClock([EventTempo(0, 120.), EventTempo(3, 180.)], .2)
        audio = AudioFeatures(rng.random((len(seconds), 98), dtype=np.float32), seconds,
                              rng.random((800, 1024)).astype(np.float16), seconds[::3],
                              24., dict(backend='mert', audio_sha256='synthetic'))
        points = [EventPoint(Fraction(i, 2), str(i % 8 + 1)) for i in range(100)]
        song = ComposerV2Song('fixture', Path('c'), Path('a'), 5, 13., points, self.clock,
                              Fraction(60), np.zeros(16, np.float32), audio=audio)
        song.summary = audio.summary()
        song.summary['beats'] = _beats_at_seconds(self.clock, song.summary['times_sec'])
        song.point_beats = [p.beat for p in points]
        self.songs = [song]
        self.windows = [(0, i) for i in range(0, 96, 4)]
        self.lengths = [40] * len(self.windows)
        self.max_tokens = 512
        self.codec = StreamCodec.fit([p.note_text for p in points])
        self.history_beats, self.window_beats, self.future_beats = 16, 16, 4
        self.local_audio_block_beats = 2
        self.cache_dir = None

    def __getitem__(self, index):
        song = self.songs[0]
        begin = self.windows[index][1]
        cursor = song.points[begin - 1].beat if begin else Fraction(0)
        return self.build_stream(song, song.points, cursor, _reference_index=index,
                                 _prefix_end=begin, target=song.points[begin:begin+4],
                                 training=True, reference_start=None)


def check_batches():
    data = Windows()
    sampler = FullInputBatchSampler(data, 2, 4, source_batch_size=2,
                                   seed=7, order=AUDIO_LOCAL_BATCH_ORDER)
    rng = torch.get_rng_state()
    for step, indices in enumerate(sampler):
        assert sorting_source.get() is None
        assert all('bank_semantic' not in row and '_deferred_audio' in row
                   for row in sampler.prepared.items.values())
        assert len(sampler.prepared.items) == 8 - (step % 4) * 2
        eager = collate_stream([data[i] for i in indices])
        deferred = collate_stream([sampler.prepared[i] for i in indices])
        assert eager.keys() == deferred.keys()
        for name, value in eager.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, deferred[name], atol=0., rtol=0.)
    assert not sampler.prepared.items
    assert torch.equal(rng, torch.get_rng_state())


def check_writing_cache():
    data = Windows()
    profile = SimpleNamespace(semantic=np.zeros((50, 256), np.float32),
                              onset=np.zeros((50, 12)), onset_raw=np.zeros((50, 12)))
    data._profile = lambda song: profile
    songs = [SimpleNamespace(stream_cache_key=str(i), clock=data.clock,
                             summary=data.songs[0].summary) for i in range(16)]
    with patch.object(local_writing, 'audio_rows', wraps=local_writing.audio_rows) as build:
        for _ in range(3):
            for song in songs:
                data.writing_features(song, [0, 1])
        assert build.call_count == len(songs)
    with patch('maichart.composer_v2.stream_data._WRITING_CACHE_BYTES', 1):
        data._writing_audio_cache.clear()
        data.writing_features(songs[0], [0])
        assert not data._writing_audio_cache


def check_validation_hand_labels():
    from maichart.composer_v2 import hand_label_cache as hands
    data = Windows()
    songs = [SimpleNamespace(chart_sha256=str(i), difficulty=5, learning_role='full',
                             clock=data.clock, points=data.songs[0].points[:i + 1], end_beat=60)
             for i in range(3)]
    dataset = SimpleNamespace(cache_dir=Path('.'), songs=songs)
    def cached(roots, key, count):
        return np.ones((count, hands.N_FIELDS), dtype=np.int8)
    with patch.object(hands, '_read_cached', side_effect=cached):
        contract, stats = hands.prepare(dataset, limit=0, workers=1, song_indices={1})
        assert stats['unique_selected'] == 1 and contract['selection_scope'] == 'validation_windows_v1'
        assert [hasattr(s, 'hand_memory_labels') for s in songs] == [False, True, False]
        _, stats = hands.prepare(dataset, limit=1, workers=1, song_indices={2})
        assert stats['unique_selected'] == 0
        legacy, stats = hands.prepare(dataset, limit=0, workers=1)
        assert stats['unique_selected'] == 3 and 'selection_scope' not in legacy


if __name__ == '__main__':
    torch.set_num_threads(1)
    check_summary()
    check_batches()
    check_writing_cache()
    check_validation_hand_labels()
    print('PASS: bounded summary and writing caches, sorted frames bit-identical to eager loading')
