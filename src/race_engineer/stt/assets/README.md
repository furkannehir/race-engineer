# Radio cues

The installed `radio-open.wav` layers the original `02-soft` squelch with the user-provided
`radio_beep.mp3`. `radio-close.wav` layers the soft closing squelch with the **reversed decoded
beep waveform**. The supplied MP3 is preserved unchanged.

Both installed cues are mono PCM16 at 48 kHz: opening 340 ms, closing 460 ms. The beep's first
20 ms of quiet preroll is trimmed and its edges faded. It starts 30 ms into the opening and
120 ms into the closing; the closing ends with a static tail. Mix peak amplitude is capped
at 0.23 full scale before the application's volume setting. Runtime playback uses only these
WAVs and does not need an MP3 decoder.

The procedural squelch components come from `scripts/build_radio_cues.py` under the
project's GPL-3.0 license. The maintainer confirmed in the 0.1.0 release conversation
that the beep is an original project asset. This provenance confirmation is recorded
in `distribution/REVIEW-0.1.0.md`; the beep and derived mixes use the project's license.

Listen to the installed mixed pair without starting the engineer:

```powershell
Invoke-Item src\race_engineer\stt\assets\radio-open.wav
Invoke-Item src\race_engineer\stt\assets\radio-close.wav
```

Regenerate the mix with the existing STT runtime (its SoundFile decoder handles the MP3):

```powershell
.\data\stt-prototype\runtime\Scripts\python.exe scripts\build_radio_cues.py --replace
```

The experiment variants, intermediate audio and HTML previews have been removed. Only the
selected WAV pair, unchanged MP3 source and single reproducible builder are retained. The MP3
is a source asset, excluded from the installed runtime package; only the WAVs and this README
are packaged.

## Error cue

`radio-error.wav` plays when a push-to-talk turn has no answer and no voice to say so,
for example when the voice worker is down. Two falling tones (660 Hz, then 440 Hz) sit over
the soft closing squelch, so it can't be mistaken for the push-to-talk beep. It's 460 ms,
mono PCM16 at 48 kHz, with the same 0.23 peak cap as the other cues. It's fully procedural,
so it needs no MP3 decoder:

```powershell
.\.venv\Scripts\python.exe scripts\build_radio_cues.py --cue error --replace
```

## Status lines

`status-*.wav` are short spoken lines ("Say again?", "Stand by.") for a push-to-talk turn
that has no answer, in English and Turkish. They play through the cue player at the
speech volume, so they start instantly and still work when the voice worker is down.

They were recorded once in the built-in Chatterbox voice (Chatterbox 0.1.7 and the pinned
MIT-licensed ResembleAI/chatterbox model) by `scripts/build_status_lines.py`. The script
keeps a take only when it isn't longer than its words justify and speech recognition hears
its words. `status-lines.json` records each line's text, take, length and sha256, and the
voice that recorded it. A test fails when a line's wording or the voice changes without a
new recording:

```powershell
.\data\tts-chatterbox\runtime\Scripts\python.exe scripts\build_status_lines.py
```

Mono PCM16 at 48 kHz, at most 5 s each.
