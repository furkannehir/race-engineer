"""Short spoken lines for a push-to-talk turn that ends without an answer.

The driver can't read the screen while racing, so a turn that has no answer still ends
with something they hear. Each line is pre-rendered once in the engineer's voice by
`scripts/build_status_lines.py`, so it plays instantly, even when the voice worker is down.
"""

from typing import Literal

from race_engineer.core.conversation import RadioLanguage

StatusLine = Literal[
    "say_again", "cant_get", "lost_telemetry", "missed", "go_ahead_again", "stand_by",
    "no_answer",
]

STATUS_LINES: dict[StatusLine, dict[RadioLanguage, str]] = {
    # Nothing clear was heard.
    "say_again": {"en": "Say again?", "tr": "Tekrar söyler misin?"},
    # The engineer understood but couldn't produce a safe answer.
    "cant_get": {"en": "Can't get that one, ask again.", "tr": "Anlamadım, tekrar sor."},
    # Telemetry was lost or the session changed during the turn.
    "lost_telemetry": {
        "en": "Lost telemetry, ask again.",
        "tr": "Telemetri kesildi, tekrar sor.",
    },
    # An answer existed but expired before it could play.
    "missed": {"en": "Missed that one, ask again.", "tr": "Duyamadım, tekrar sor."},
    # A critical call took the radio while the driver was talking.
    "go_ahead_again": {"en": "Go ahead again.", "tr": "Şimdi tekrar sor."},
    # The answer is taking longer than usual (phase 2, step 5).
    "stand_by": {"en": "Stand by.", "tr": "Biraz bekle."},
    # The answer ran past the time limit with nothing read. Not "ask again": a slow
    # model would be just as slow the second time.
    "no_answer": {"en": "No answer in time.", "tr": "Zamanında cevap veremedim."},
}

STATUS_MANIFEST = "status-lines.json"


def status_asset(line: StatusLine, language: RadioLanguage) -> str:
    """The packaged WAV name for one line, next to the push-to-talk cues."""
    return f"status-{line.replace('_', '-')}-{language}.wav"
