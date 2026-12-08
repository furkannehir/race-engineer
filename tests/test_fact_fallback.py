from datetime import UTC, datetime

from race_engineer.core.intelligence import EvidenceItem
from race_engineer.intelligence.fact_fallback import fallback_speech, radio_facts


def item(evidence_id, metric, value, *, subject="player", unit=None, claim=None):
    return EvidenceItem(
        evidence_id=evidence_id, session_id="s", source_sequence=1,
        observed_at=datetime(2026, 12, 8, tzinfo=UTC), kind="measurement",
        temporal_scope="current", subject=subject, metric=metric, value=value, unit=unit,
        claim=claim, source_fields=("test",),
    )


def speech(evidence, language="en"):
    tokens = {fact.evidence_id: "{{" + fact.metric + "}}" for fact in evidence}
    return fallback_speech(radio_facts(tuple(evidence), tokens, language))


def test_each_labelled_fact_becomes_a_short_sentence_in_the_reply_language():
    gap = item("gap", "gap_s", 1.6, subject="car_behind", unit="s")
    fuel = item("fuel", "fuel_l", 24.0, unit="l")
    assert speech([gap, fuel]) == "Gap behind, {{gap_s}}. Fuel, {{fuel_l}}."
    assert speech([gap, fuel], "tr") == "Arkadaki araçla fark, {{gap_s}}. Yakıt, {{fuel_l}}."


def test_facts_without_a_clear_topic_are_never_spoken_alone():
    verdict = item("first", "is_first", False)
    rival = item("rival", "position", 3, subject="opponent:7", unit="position")
    assert speech([verdict, rival]) is None
    # A labelled fact is still spoken; at most two keep the line short.
    laps = item("laps", "race_laps_remaining", 9, unit="laps")
    last = item("last", "last_lap_time_s", 92.5, unit="s")
    best = item("best", "best_lap_time_s", 91.0, unit="s")
    assert speech([verdict, laps, last, best]) == (
        "Laps remaining, {{race_laps_remaining}}. Last lap, {{last_lap_time_s}}."
    )
