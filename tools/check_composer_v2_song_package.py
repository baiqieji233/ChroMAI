"""Regression checks for playable chart packages, including failed exports."""
import json
import wave
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from maichart.composer_v2.song_package import playable_head_flags, write_generated_chart
from maichart.event_timing import EventPoint, EventTempo, parse_event_chart
from maichart.generation.muri.parser import parse_markers
from maichart.generation.playback_grid import PlaybackGridError


def check_packages(root):
    audio = root / 'input.wav'
    with wave.open(str(audio), 'wb') as wav:
        wav.setparams((1, 2, 24000, 0, 'NONE', ''))
        wav.writeframes(bytes(4800))
    points = [EventPoint(Fraction(0), '1/2')]
    metadata = dict(tempo_changes=[EventTempo(Fraction(0), 120.)], end_beat=Fraction(4),
                    difficulty=5, explicit_taps=True)
    requested = root / 'custom' / 'draft.txt'
    chart = requested.parent / 'song_package' / 'maidata.txt'
    track = chart.with_name('track.wav')
    for _ in range(2):
        result = write_generated_chart(requested, points, package_audio=audio, **metadata)
        assert result == requested and chart.read_bytes() == result.read_bytes()
        assert track.read_bytes() == audio.read_bytes()

    # A repeated head BREAK was accepted by our marker parser but rejected
    # in the preview. Keep the distinct track BREAK and exact chart clock.
    note = '6/2bxbv1b[4:3]'
    normal = '6/2bxv1b[4:3]'
    point = EventPoint(Fraction(1, 56), note)
    for dest, music in ((root/'loose.txt', None), (requested, audio)):
        result = write_generated_chart(dest, [point], package_audio=music, **metadata)
        assert parse_event_chart(result, 5).points == [EventPoint(point.beat, normal)]
    assert point.note_text == note and chart.read_bytes() == requested.read_bytes()
    def actions(text):
        markers, errors, _ = parse_markers('(120){4}' + text + ',E')
        assert markers and not errors
        return [tuple(m.get(k) for k in ('type', 'lane', 'head_break', 'head_ex',
                    'track_break', 'slide_segment_keys', 'end_second')) for m in markers]
    assert actions(note) == actions(normal)
    assert playable_head_flags('8xbx-4[4:1]b*<6[8:1]/1xb') == '8xb-4[4:1]b*<6[8:1]/1xb'
    for stable in ('2bxv1b[4:3]', '1b-5[8:1]b', '3x/3b', '2xhb[8:1]', 'A2b/1xx'):
        assert playable_head_flags(stable) == stable

    old = root / 'existing'
    old.mkdir()
    output = old / 'maidata.txt'
    output.write_bytes(b'existing chart')
    stale = old / 'track.mp3'
    stale.write_bytes(b'existing audio')
    try:
        write_generated_chart(output, points, package_audio=audio, **metadata)
    except ValueError:
        assert output.read_bytes() == b'existing chart' and stale.read_bytes() == b'existing audio'
        assert not (old / 'track.wav').exists()
    else:
        raise AssertionError('A second competing track was allowed')

    # A failed 1.0.1 export must retain exact beats and leave the earlier chart alone.
    stale.unlink()
    impossible = points + [EventPoint(Fraction(1, 2147483659), '3')]
    try:
        write_generated_chart(output, impossible, package_audio=audio, **metadata)
    except PlaybackGridError:
        backup, = old.glob('*.exact-*.chart.json')
        assert json.loads(backup.read_text('utf-8'))['points'] == [p.to_dict() for p in impossible]
        assert output.read_bytes() == b'existing chart'
        assert set(old.iterdir()) == {backup, output}
    else:
        raise AssertionError('An unrepresentable chart was published')


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        check_packages(Path(directory))
    print('PASS: custom name, repeat export, conflicting track and exact timing recovery.')
