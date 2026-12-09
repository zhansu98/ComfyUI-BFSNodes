# BFS Voice Pick

Picks the stretches of one voice out of a voice track by its pitch, so that this voice can be given another voice
and everything else stays as it is. It is the first of three nodes:

```text
voice track -> BFS Voice Pick -> BFS Voice Convert -> BFS Voice Join -> the finished sound
```

Give it a voice track without music or noise: the `vocals` of Mel-Band RoFormer Sampler, or a clean recording.

## Inputs

| input | default | meaning |
|---|---|---|
| `audio` | | The voice track to pick from. |
| `pitch_low_hz` | 60 | Speech whose middle pitch is at or above this is picked. |
| `pitch_high_hz` | 1000 | Speech whose middle pitch is at or below this is picked. With both defaults all speech is picked. |
| `silence_db` | 35 | How much quieter than the voice a moment must be to count as a pause. Sound below that is never picked. |

## Outputs

| output | meaning |
|---|---|
| `voice` | The picked speech, silence everywhere else. Same length, rate and channels as the input. Connect it to BFS Voice Convert, and to Preview Audio to hear what will be replaced. |
| `rest` | Everything that was not picked. `voice` and `rest` added together are the input again. Connect it to BFS Voice Join, and to Preview Audio. |
| `pick` | Where the voice was picked and how loud it was. Connect it to BFS Voice Join. |
| `report` | The pitch found in the sound, and every stretch with its time, its pitch and whether it was picked. Connect Preview as Text. |

## How to use it

1. Run it with the defaults and read the report. When it finds two voices it says so and proposes a value:

   ```text
   Two groups of pitch: around 120 Hz (117 to 123, 2.0 s) and around 330 Hz (321 to 339, 2.0 s).
   To pick only the lower one set pitch_high_hz to 200; only the higher one: pitch_low_hz 200.
   ```

2. Set that value, run again, and play `voice` and `rest`. `voice` should hold only the voice to replace, `rest`
   everything else.
3. The list of stretches at the end of the report shows what was done with each (`picked` or `left`) and when, so
   a stretch that went the wrong way can be found by its time.

## Good to know

- A voice is told from another by its pitch only. A low and a high voice (often a man and a woman) part well.
  Two voices of about the same pitch cannot be parted this way.
- Speech is taken stretch by stretch, from pause to pause, by the middle pitch of the stretch. Sounds without a
  pitch (s, f, t, breaths) go with the speech they belong to.
- A stretch marked `mixed` in the report has a good part of its pitch outside the range: both voices may be in it,
  or one voice crossed the border. Listen to it in `voice` and `rest`.
- It cannot part two people talking at once: such a stretch is picked whole or left whole.
- The same person can speak in two ranges (excited and calm). The report then shows two groups as well. Two
  groups are named as soon as the speech can be parted at some pitch so that each part holds a second or more
  and the middles of the two parts lie 8 semitones or more apart, also when one of them is only a few words. In
  a long recording a few seconds of one voice far from its usual pitch can be named a second group too: the
  seconds in the line say how much it is. Listen before you decide; to replace both, leave the defaults.
- Two voices less than 8 semitones apart (four lines of the pitch chart) are too close for the proposal. It can
  still name two groups, with a value that lies inside one of the two voices: one group is then much shorter
  than that person speaks. When a group holds less than a tenth of the speech the report says so and points
  at the chart. Two voices show there as two heaps with little or nothing in the lines between them; set the
  value in those lines yourself, and listen to `voice` and `rest`.
- The value proposed is a whole number of Hz, so it can be typed into `pitch_low_hz` or `pitch_high_hz` as it
  stands.
- Background sound in `voice` (wind, a room): lower `silence_db`. Quiet ends of words missing from `voice`:
  raise it.
- The picked stretches begin and end with a fade of 20 ms, in a pause where there is one, so nothing clicks.
- The pitch is read 100 times a second, from about 60 to about 1000 Hz (a voice right at one of the two ends
  may be missed). In loud noise it finds little or no pitch; such speech is not picked. Separate the voice first.
- The sample rate, the length and the channels stay. Both channels of a stereo sound are picked at the same
  moments.
- Nothing found is not an error: `voice` is silence, `rest` is the input, and the report says why.
- One sound at a time: a batch of several sounds stops the run.
