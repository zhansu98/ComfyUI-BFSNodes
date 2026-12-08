# BFS Voice Tone

A gentle tone control for generated speech. It turns the highs down and can lift the body of the voice. Put it
after VoxCPM TTS (or VoxCPM Voice Cloning), before the node that saves or plays the sound.

## Why

VoxCPM2 hears sound only up to 8 kHz. Everything above 8 kHz in its 48 kHz output is made up by the model, and that
made-up top can sound tinny. In the voice this node was made for it was there with a LoRA and without one, and
turning the highs down took the edge off.

## Inputs

| input | default | meaning |
|---|---|---|
| `audio` | | The speech to shape. |
| `highs_cut_db` | 5 | How far the highs are turned down, in dB. 0: off. More sounds duller. |
| `highs_from_hz` | 7500 | The middle of the cut. At this frequency half of the cut is reached, well above it the whole cut. It fades in gently from about half this frequency. With a large cut it starts lower. |
| `body_boost_db` | 0 | How far the body of the voice is lifted, in dB. 0: off. Try 2 for a thin voice; much more sounds boomy. |
| `body_hz` | 200 | Where the body is lifted: the full boost at this frequency, less to both sides (about a third of it one octave away). Set it by ear. |

With both amounts at 0 the sound is handed on untouched.

What the default cut (5 dB, 7500 Hz) does:

| at | 2 kHz | 4 kHz | 6 kHz | 7.5 kHz | 10 kHz | 12 kHz | 16 kHz |
|---|---|---|---|---|---|---|---|
| dB | 0.0 | -0.4 | -1.5 | -2.5 | -3.8 | -4.3 | -4.8 |

## Output

| output | meaning |
|---|---|
| `audio` | The same speech with its tone shaped. The length and the sample rate stay; nothing is shifted in time. |

## Good to know

- Set it by ear. Start with the defaults, then change one value at a time and compare.
- The cut makes the top quieter; it cannot put back highs the model never made. If the voice then sounds too dull,
  use a smaller cut or a higher `highs_from_hz`.
- If the result would go above full scale (a large boost on a loud voice, or a sound that already arrives above
  full scale), the whole sound is turned down just far enough, and the console says by how much. The two channels
  of a stereo sound are turned down together.
- It is made for generated speech, seconds to minutes long. While it works it needs 10 to 20 times the memory of
  the sound (about 1.5 GB for ten minutes of mono sound at 48 kHz).
- It is not for training clips. BFS Voice Dataset's clips should stay as recorded: the model learns the voice from
  them, and VoxCPM2 does not hear their highs anyway.
- A value fed from another node must be inside the widget's range; outside it the run stops with the input's name.
