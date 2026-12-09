# BFS Voice Join

Puts the converted voice back where BFS Voice Pick took the old one out, at the old voice's level, over the rest
of the voice track and the background. Outside the picked stretches the result is the original sound.

```text
Mel-Band RoFormer Sampler (vocals) -> BFS Voice Pick (voice) -> BFS Voice Convert (audio) -> BFS Voice Join (converted)
                                      BFS Voice Pick (rest)  ------------------------------> BFS Voice Join (rest)
                                      BFS Voice Pick (pick)  ------------------------------> BFS Voice Join (pick)
Mel-Band RoFormer Sampler (instruments) ---------------------------------------------------> BFS Voice Join (background)
```

## Inputs

| input | default | meaning |
|---|---|---|
| `converted` | | BFS Voice Convert's `audio`: the picked speech in the new voice. |
| `pick` | | BFS Voice Pick's `pick`: where the voice was picked. |
| `rest` | | BFS Voice Pick's `rest`: everything of the voice track that was not picked. |
| `voice_gain_db` | 0 | 0: the new voice is as loud as the voice it replaces. Above 0 louder, below quieter. |
| `background_gain_db` | 0 | 0: the background is as loud as in the original. Lower it to turn wind or music down; -60 is as good as off. |
| `background` | | Optional. The sound without the voices: the `instruments` of the separation node. Left out: only the voice track is joined. |

## Outputs

| output | meaning |
|---|---|
| `audio` | The finished sound, with `rest`'s length and sample rate. |
| `report` | By how much the new voice was turned up or down, whether the whole was turned down to stay under full scale, and whether `rest` held sound where the voice was picked. |

## Good to know

- Outside the picked stretches nothing of `converted` comes through, whatever is in it. A converter fills pauses
  with a little noise; that noise is left out.
- The new voice is brought to the level the old voice had over all picked stretches together, by at most 20 dB up
  or down (the report says when that limit was reached). Loud and soft stretches follow the converter, not the
  old voice, stretch by stretch.
- `converted` and `background` may have another sample rate than `rest`; they are brought to `rest`'s. A length
  that is a little off (up to 0.1 s) is made up with silence or cut at the end. More than that stops the run: it
  is not the same sound.
- `pick` and `rest` must come from the same BFS Voice Pick, of the same run. BFS Voice Pick's `rest` is silent
  wherever the voice was picked, and the node looks there. A `rest` that is there no more than 6 dB quieter than
  the picked voice (about half as loud), or louder, stops the run. Most often it is another sound: the vocals of
  the separation node, or BFS Voice Pick's `voice`. A `rest` that was changed a great deal after BFS Voice Pick
  stops the same way (music mixed into it, a long echo laid over a quiet voice): music belongs into
  `background`. A `rest` that is quieter there but not silent is joined, and the report says so: if you changed
  `rest` after BFS Voice Pick, what the change left there is now under the new voice.
- The node cannot tell every wrong sound. One that is silent where this voice was picked is joined without a
  word: the `rest` of a BFS Voice Pick that picked more than this one, for example; the voices it picked
  besides are then missing from the result.
- Stereo: the new voice sits in the middle. Where the old voice sat, left or right, is not kept. Its level is
  that of the old voice in the average of the channels: a voice that sat on one side only comes back in the
  middle about 6 dB quieter than it was on its side, and a voice whose two channels are partly out of phase
  quieter still; `voice_gain_db` makes up for that. With a one-channel voice track and a two-channel background
  (or the reverse) the result has two channels.
- What the separation left of the old voice in the background stays there, faintly, under the new voice. Only
  `background_gain_db` turns it down, and everything else in the background with it.
- If the result would go above full scale, the whole sound is turned down just far enough, all channels alike,
  and the report and the console say by how much.
- With nothing picked the result is `rest` and the background, without a new voice.
- A `converted` that is silent where the voice was picked stops the run: it is then not the converted sound of
  this pick.
- A gain fed from another node must be inside the widget's range; outside it the run stops with the input's name.
