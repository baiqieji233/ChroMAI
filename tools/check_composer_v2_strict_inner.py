"""CPU regression check for contact attribution, guard modes and exhaustion."""
from fractions import Fraction

from maichart.composer_v2.exhaustion import admit_physical_conflict
from maichart.composer_v2.generate import _check_window, _new_guard, parser
from maichart.composer_v2.tail_guard import playability_options
from maichart.event_timing import EventPoint, EventTempo
from maichart.generation.miacode_conflicts import _analyze_exact, _strict_evidence
from maichart.generation.miacode_python import analyze_inote
from maichart.generation.muri.strict_inner import strict_inner_findings


BPMS = (90, 120, 150, 180, 200, 240)


def guard(bpm, mode, first=0.):
    args = parser().parse_args([
        "--checkpoint", "unused.pt", "--audio", "unused", "--output", "unused",
        "--strict-inner", mode, "--intercept-tap-on-slide",
    ])
    return _new_guard([EventTempo(0, bpm)], first, 10., guard_options=playability_options(args))


def check_early_completion(bpm, first):
    points = [EventPoint(Fraction(i, 4), text)
              for i, text in enumerate(("1>4[8:1]", "2", "3", "4"))]
    control = [EventPoint(0, "1-5[8:1]"), *points[1:]]
    for mode in ("off", "report", "enforce"):
        base = guard(bpm, mode, first)
        assert _check_window(base, control)[0] is not None
        assert base.strict_inner_report(control)["confirmed"] == 0
        prefix, _ = _check_window(base, points[:-1])
        assert prefix is not None
        failures = []
        accepted, _ = _check_window(prefix, [points[-1]], failures)
        assert (accepted is None) == (bpm <= 120 or mode == "enforce")
        if failures:
            assert len(failures) == 1
            expected = "miacode_SlideTooFast" if bpm <= 120 else "miacode_StrictInner"
            assert failures[0]["kind"] == expected
            assert failures[0]["note_beats"] == ["0", "3/4"]
        if mode == "enforce":
            # The broad "continue and report" policy cannot undo this opt-in.
            assert admit_physical_conflict(prefix, [(points[-1], failures)], points[-2].beat) is None
            try:
                base.strict_inner_report(points)
            except RuntimeError as exc:
                assert "严格内无" in str(exc)
            else:
                raise AssertionError("Final replay allowed an unresolved strict conflict")
        elif mode == "report":
            result = base.strict_inner_report(points)
            assert result["confirmed"] == 1 and not result["uncertain"]
            finding, = result["findings"]
            assert finding["cause_raw"] == "4"
            assert finding["completed_second"] < finding["trace_second"]
            assert finding["native_too_fast"] == (bpm <= 120)
        else:
            assert not base.strict_inner_report(points)["findings"]


def check_tail(bpm):
    base = guard(bpm, "enforce")
    head = EventPoint(0, "1-5[8:1]")
    failures = []
    assert _check_window(base, [head, EventPoint(Fraction(3, 2), "5")], failures)[0] is None
    assert [item["kind"] for item in failures] == ["miacode_TapOnSlide"]
    assert _check_window(base, [head, EventPoint(Fraction(3, 2), "6")])[0] is not None


def check_ambiguous_contacts():
    cases = {
        "1>4[0.25##8:1],2,3,4": "near_or_after_launch",
        "1>4[8:1]*-5[8:1],2,3,4": "shared_path",
        "1>4[8:1],,3,4": "skipped_or_incomplete_path",
        "1>4[8:1],2,3,4/A4": "other_contacts_also_complete",
    }
    for text, expected in cases.items():
        raw = analyze_inote("(180){16}" + text + ",E")
        assert raw["ok"]
        finding, = strict_inner_findings(raw)
        assert not finding["confirmed"] and finding["reason"] == expected
    raw = analyze_inote("(180){16}1>4[8:1],2,3,4,E")
    segment = raw["marker_states"][0]["slide_segments"][-1]
    segment["judge_areas"][-1]["time"] = -1.
    assert not strict_inner_findings(raw), "Fallback completion is not a real hit"


def check_replay_cache():
    points = [EventPoint(Fraction(i, 4), text)
              for i, text in enumerate(("1>4[8:1]", "2", "3", "4"))]
    base = guard(180, "report", .396)
    base.tempo.append(EventTempo(Fraction(1, 2), 200))
    _analyze_exact.cache_clear()
    _strict_evidence.cache_clear()
    finding, = base.strict_inner_report(points)["findings"]
    assert finding["confirmed"] and finding["trace_second"] == .396 + 60 / 180
    # 396 ms offset + 1/2 beat at 180 BPM + 1/4 beat at 200 BPM.
    assert finding["completed_tick"] == 115
    finding["confirmed"] = False
    assert base.strict_inner_report(points)["confirmed"] == 1
    assert _analyze_exact.cache_info().misses == _strict_evidence.cache_info().misses == 1
    assert _strict_evidence.cache_info().hits == 1
    base.first = 0.
    earlier, = base.strict_inner_report(points)["findings"]
    assert earlier["completed_tick"] == 44
    base.tempo.pop()
    assert base.strict_inner_report(points)["findings"][0]["completed_tick"] == 45
    assert _strict_evidence.cache_info().misses == 3


if __name__ == "__main__":
    for bpm in BPMS:
        for first in (0., .396):
            check_early_completion(bpm, first)
        check_tail(bpm)
    check_ambiguous_contacts()
    check_replay_cache()
    print("Verified six tempos, two offsets, all strict modes, tail checks and ambiguous contacts.")
