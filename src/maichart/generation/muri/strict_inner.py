"""Identify slides completed by other contacts, including in-window Perfects."""
from __future__ import annotations

from .model import EPS, TPS, head_key, start_tick
from .runtime import _action_pads, _merged_points, build_actions, simple_notes
from .slide import slide_states, step_slides


MODES = ("off", "report", "enforce")


def validate_mode(value):
    if value not in MODES:
        raise ValueError("严格内无模式须为 off、report 或 enforce")
    return value


def _without_contact(actions, marker, cause_key):
    """Replay this one judge up to launch, removing only the final foreign input."""
    states = slide_states([marker])
    state = states[0]
    # Preserve the recording's tick phase. Include one preceding sample so
    # releases right on the first available tick retain their original cause.
    first = max(0, start_tick(state["available_second"]) - 1)
    stop = start_tick(state["shoot_second"])
    relevant = [a for a in actions if a.marker["key"] != cause_key
                and a.end >= first / TPS and a.begin < stop / TPS]
    previous = {}
    tick, cursor, active = first, 0, []
    while tick < stop:
        now = tick / TPS
        while cursor < len(relevant) and relevant[cursor].begin <= now + EPS:
            active.append(cursor)
            cursor += 1
        points, _ = _merged_points(relevant, active, now)
        down = _action_pads(relevant, points, now)
        released = {pad: cause for pad, cause in previous.items() if pad not in down}
        step_slides(states, now, down, released)
        if state["judged"]:
            return state["judge_second"]
        previous = down
        active = [i for i in active if now + EPS < relevant[i].end]
        tick += 1
        if not active and not down:
            if cursor == len(relevant):
                break
            tick = max(tick, start_tick(relevant[cursor].begin))
    return None


def _uncertain_reason(marker, areas, cause, when):
    if when + 1 / TPS + EPS >= marker["slide_trace_second"]:
        return "near_or_after_launch"
    if len(marker["slide_segment_keys"]) != 1:
        return "chained_slide"
    if any(marker.get(k) for k in ("same_head_slide", "before_slide", "after_slide", "covered_by_wifi")):
        return "shared_path"
    if not cause or cause["type"] not in ("tap", "hold", "touch", "touch_hold"):
        return "shared_or_unmapped_source"
    if any(area["skipped"] or not area["cause_marker_key"] for area in areas):
        return "skipped_or_incomplete_path"
    if any(area["cause_type"] in ("slide", "wifi") for area in areas):
        return "other_slide_in_path"
    return None


def strict_inner_findings(raw):
    """Read actual area hits. A fallback completion time is never an observed hit."""
    if not raw["marker_states"]:
        return []
    markers = {m["key"]: m for m in raw["markers"]}
    actions = None
    findings = []
    for state in raw["marker_states"]:
        if state["marker_type"] not in ("slide", "wifi"):
            continue
        marker = markers[state["marker_key"]]
        if state["marker_type"] == "wifi":
            # The three lanes may be judged by different contacts. Make
            # shared attribution visible but never veto on that evidence.
            lanes = state["wifi_lane_judge_areas"]
            if not lanes or any(not lane or lane[-1]["time"] < 0 for lane in lanes):
                continue
            final = max((lane[-1] for lane in lanes), key=lambda hit: hit["time"])
            when = state["wifi_completed_second"]
            reason = "wifi_lanes"
        else:
            areas = state["slide_segments"][-1]["judge_areas"]
            if not areas:
                continue
            final = areas[-1]
            when = final["time"]
            reason = None
        cause_key = final["cause_marker_key"]
        if when < 0 or final["skipped"] or not cause_key:
            continue
        if cause_key in (marker["key"], head_key(marker)) or when + EPS >= state["critical_second"]:
            continue
        cause = markers.get(cause_key)
        if reason is None:
            reason = _uncertain_reason(marker, areas, cause, when)
        if reason is None:
            if actions is None:
                notes, _ = simple_notes(raw["markers"])
                actions = build_actions(raw["markers"], notes)
            if _without_contact(actions, marker, cause_key) is not None:
                reason = "other_contacts_also_complete"
        findings.append(dict(
            marker_key=marker["key"], cause_marker_key=cause_key,
            raw=marker["raw"], cause_raw=cause["raw"] if cause else None,
            head_second=marker["second"], trace_second=marker["slide_trace_second"],
            critical_second=state["critical_second"], end_second=marker["end_second"],
            completed_tick=round(when * TPS), completed_second=when,
            confirmed=reason is None, reason=reason or "foreign_completion_before_launch",
            native_too_fast=state["early_cleared"],
        ))
    return findings
