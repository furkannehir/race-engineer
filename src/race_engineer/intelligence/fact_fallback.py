"""A plain spoken answer built from tool facts, for when the model's wording fails twice.

The driver asked for data and the tools read it, so they hear the reading rather than
"Can't get that one". The sentence is a label and a reference token per fact ("Gap behind,
{{gap}} seconds."), so it goes through the same grounding as a model reply and every
number still comes from current evidence.

Facts use the shape phase 7 makes universal: `{token, say, value, unit}`, here with the
label the fallback needs. Only facts with a clear label are spoken: a bare "Yes" or "P5"
with no topic would confuse more than "Can't get that one".
"""

from dataclasses import dataclass

from race_engineer.core.intelligence import EvidenceItem

# metric -> (English, Turkish) label. Units come from the fact's own wording.
_LABELS: dict[str, tuple[str, str]] = {
    "position": ("Position", "Sıra"),
    "fuel_l": ("Fuel", "Yakıt"),
    "fuel_laps_remaining": ("Fuel range", "Yakıt menzili"),
    "last_lap_time_s": ("Last lap", "Son tur"),
    "best_lap_time_s": ("Best lap", "En iyi tur"),
    "race_laps_remaining": ("Laps remaining", "Kalan tur"),
    "laps_completed": ("Laps completed", "Tamamlanan tur"),
    "total_laps": ("Race distance", "Yarış mesafesi"),
    "damage": ("Damage", "Hasar"),
    "engine_warnings": ("Engine", "Motor"),
    "tyre_compound": ("Tyres", "Lastik"),
    "tyre_wear": ("Wear", "Aşınma"),
    "tyre_tread": ("Tread", "Diş"),
    "most_worn_tyre": ("Most worn", "En aşınmış"),
    "track_wetness": ("Track", "Pist"),
    "wet_tyres": ("Race control", "Yarış yönetimi"),
    "track_temp": ("Track temperature", "Pist sıcaklığı"),
    "air_temp": ("Air temperature", "Hava sıcaklığı"),
    "incidents": ("Incidents", "Olaylar"),
    "incident_limit": ("This session", "Bu seansta"),
    "incidents_left": ("Left before the limit", "Sınıra kalan"),
    "fuel_to_add": ("Fuel", "Yakıt"),
    "tyre_change": ("New tyres", "Yeni lastik"),
    "required_repair_s": ("Required repairs", "Zorunlu tamir"),
    "optional_repair_s": ("Optional repairs", "İsteğe bağlı tamir"),
    "session_fastest_lap_s": ("Fastest lap", "En hızlı tur"),
    "no_fastest_lap": ("Fastest lap", "En hızlı tur"),
    "fastest_driver": ("Fastest driver", "En hızlı sürücü"),
    "clear_ahead": ("Ahead", "Önünde"),
    "clear_behind": ("Behind", "Arkanda"),
    "time_remaining_s": ("Time remaining", "Kalan süre"),
}
_GAP_LABELS = {
    "car_ahead": ("Gap ahead", "Öndeki araçla fark"),
    "car_behind": ("Gap behind", "Arkadaki araçla fark"),
}
_MAX_FACTS = 2


@dataclass(frozen=True)
class Fact:
    token: str
    say: str | None
    value: object
    unit: str | None
    label: str


def _label(item: EvidenceItem, language: str) -> str | None:
    if item.metric == "gap_s":
        labels = _GAP_LABELS.get(item.subject)
    elif item.metric == "position" and item.subject != "player":
        labels = None  # Another car's position needs the model to say whose.
    else:
        labels = _LABELS.get(item.metric)
    return None if labels is None else labels[language == "tr"]


def radio_facts(
    evidence: tuple[EvidenceItem, ...], tokens: dict[str, str], language: str
) -> tuple[Fact, ...]:
    """Labelled facts; `tokens` maps an evidence id to its reference token."""
    facts = []
    for item in evidence:
        label = _label(item, language)
        if label is not None and item.evidence_id in tokens:
            facts.append(
                Fact(tokens[item.evidence_id], item.claim, item.value, item.unit, label)
            )
    return tuple(facts[:_MAX_FACTS])


def fallback_speech(facts: tuple[Fact, ...]) -> str | None:
    """One short sentence per fact, or None when nothing can be said clearly."""
    if not facts:
        return None
    return " ".join(f"{fact.label}, {fact.token}." for fact in facts)
