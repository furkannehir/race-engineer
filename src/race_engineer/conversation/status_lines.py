"""Short spoken lines for a push-to-talk turn that ends without an answer.

The driver can't read the screen while racing, so a turn that has no answer still ends
with something they hear.
"""

from typing import Literal

from race_engineer.core.conversation import RadioLanguage

StatusLine = Literal["say_again", "cant_get", "lost_telemetry", "missed", "go_ahead_again"]

STATUS_LINES: dict[StatusLine, dict[RadioLanguage, str]] = {
    # Nothing clear was heard.
    "say_again": {"en": "Say again?", "tr": "Tekrar söyler misin?"},
    # The engineer couldn't produce a safe answer.
    "cant_get": {"en": "Can't get that one, ask again.", "tr": "Bunu alamadım, tekrar sor."},
    # Telemetry was lost or the session changed during the turn.
    "lost_telemetry": {
        "en": "Lost telemetry, ask again.",
        "tr": "Telemetri kesildi, tekrar sor.",
    },
    # An answer existed but expired before it could play.
    "missed": {"en": "Missed that one, ask again.", "tr": "Onu kaçırdım, tekrar sor."},
    # A critical call took the radio while the driver was talking.
    "go_ahead_again": {"en": "Go ahead again.", "tr": "Tekrar söyle."},
}
