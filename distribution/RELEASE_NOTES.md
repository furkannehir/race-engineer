# Pitward 0.3.0

Pitward now runs on your NVIDIA graphics card, and every push-to-talk press gets an
answer you can hear.

## Faster with an NVIDIA GPU

- The conversation model and the voice can both run on the GPU. Pitward finds an NVIDIA
  driver and offers **Download GPU acceleration**, about 3.6 GB on top of the usual setup.
- iRacing comes first. Pitward checks free GPU memory at the start of each session and
  stays on CPU if there isn't enough room for the simulator.
- If the GPU fails during a session, the engineer tells you and carries on with CPU.
- The panel shows whether replies run on GPU or CPU.

Machines without an NVIDIA GPU work as before, on CPU.

## Every press is heard

- The engineer always ends a press with something you can hear. When there's no answer, a
  short recorded line says why, such as "Say again?" or "Lost telemetry, ask again."
- A slow answer starts with "Stand by." If it still runs out of time, you hear the plain
  reading Pitward already has, or "No answer in time."
- If the model words a reply badly twice, you hear the plain reading instead.

## Easier numbers

- Fuel is said to one decimal ("36.6 litres") and lap times to tenths ("two oh three
  point eight").

## Upgrade

Install over your current version. Settings, profiles, history and downloaded models are
kept. On an NVIDIA machine, select **Download GPU acceleration** afterwards.

Upgrading from 0.1.x or 0.2.0 also needs **Set up local AI components**, which downloads
the 2.15 GB Ministral model. After it loads, Pitward removes the old 1.10 GB LFM model.

## Known limitations

- On CPU, speech can be too slow for racing.
- English is the main tested language. Turkish understanding is unfinished.
- The voice can occasionally add stray sounds after a sentence.
- Pit strategy, opponent lap pace and car controls aren't available.
- Builds are unsigned, so Windows may show a SmartScreen prompt.

Full list: [known issues](https://github.com/furkannehir/race-engineer/blob/main/docs/known-issues.md).
