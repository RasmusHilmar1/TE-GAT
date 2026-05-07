"""Parse respiratory events from NSRR-format XML annotations.

Works identically with real MESA XMLs and synthetic XMLs — both use
the same ``<ScoredEvent>`` format with ``Respiratory|Respiratory``
event types.

Usage
-----
::

    from src.preprocessing.event_parser import parse_respiratory_events

    events = parse_respiratory_events("staging/mesa-sleep-0042-nsrr.xml")
    # → [{"start_sec": 49.0, "duration_sec": 26.0, "type": "SpO2 desaturation"}, ...]
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

# Event concepts that count as apnea/hypopnea events for AHI and window labeling.
# These match both real MESA and synthetic XML formats.
_RESPIRATORY_KEYWORDS = {
    "obstructive apnea",
    "central apnea",
    "mixed apnea",
    "hypopnea",
    "apnea",
}

# SpO2 desaturation events are also recorded but are secondary markers,
# not counted as separate respiratory events for AHI.
_DESAT_KEYWORDS = {
    "spo2 desaturation",
    "desaturation",
}


def parse_respiratory_events(
    xml_path: str | Path,
    include_desaturations: bool = False,
) -> list[dict]:
    """Parse respiratory events from an NSRR-format XML.

    Parameters
    ----------
    xml_path : str or Path
        Path to the staging/annotation XML file.
    include_desaturations : bool
        If True, also include SpO2 desaturation events.
        Default False (only apnea/hypopnea events).

    Returns
    -------
    list[dict]
        Each dict has: ``start_sec``, ``duration_sec``, ``type``.
        Sorted by ``start_sec``.
    """
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    scored = root.find(".//ScoredEvents")
    if scored is None:
        return []

    events = []
    for ev in scored.findall("ScoredEvent"):
        event_type = ev.findtext("EventType", "")
        concept = ev.findtext("EventConcept", "")

        # Check if this is a respiratory event
        if "Respiratory" not in event_type:
            continue

        # Extract the event name (before the | delimiter)
        name = concept.split("|")[0].strip()
        name_lower = name.lower()

        is_respiratory = any(kw in name_lower for kw in _RESPIRATORY_KEYWORDS)
        is_desat = any(kw in name_lower for kw in _DESAT_KEYWORDS)

        if not is_respiratory and not (include_desaturations and is_desat):
            continue

        start = float(ev.findtext("Start", "0"))
        duration = float(ev.findtext("Duration", "0"))

        entry = {
            "start_sec": start,
            "duration_sec": duration,
            "type": name,
        }

        # Include SpO2 metadata if present
        nadir = ev.findtext("SpO2Nadir")
        if nadir is not None:
            entry["spo2_nadir"] = float(nadir)
        baseline = ev.findtext("SpO2Baseline")
        if baseline is not None:
            entry["spo2_baseline"] = float(baseline)

        events.append(entry)

    events.sort(key=lambda e: e["start_sec"])
    return events


def events_in_window(
    events: list[dict],
    window_start_sec: float,
    window_end_sec: float,
) -> list[dict]:
    """Return events that overlap with a time window."""
    return [
        e for e in events
        if (e["start_sec"] < window_end_sec
            and e["start_sec"] + e["duration_sec"] > window_start_sec)
    ]


def window_has_event(
    events: list[dict],
    window_start_sec: float,
    window_end_sec: float,
) -> bool:
    """Check if any respiratory event overlaps with a time window."""
    for e in events:
        event_end = e["start_sec"] + e["duration_sec"]
        if e["start_sec"] < window_end_sec and event_end > window_start_sec:
            return True
    return False


def window_event_coverage(
    events: list[dict],
    window_start_sec: float,
    window_end_sec: float,
) -> float:
    """Fraction of the window covered by respiratory events (0.0–1.0).

    Overlapping events are merged so coverage never exceeds 1.0.
    """
    window_len = window_end_sec - window_start_sec
    if window_len <= 0:
        return 0.0

    # Collect clipped intervals of event overlap within the window
    intervals = []
    for e in events:
        ev_start = e["start_sec"]
        ev_end = ev_start + e["duration_sec"]
        # Clip to window bounds
        clip_start = max(ev_start, window_start_sec)
        clip_end = min(ev_end, window_end_sec)
        if clip_start < clip_end:
            intervals.append((clip_start, clip_end))

    if not intervals:
        return 0.0

    # Merge overlapping intervals to avoid double-counting
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    total_covered = sum(end - start for start, end in merged)
    return min(total_covered / window_len, 1.0)
