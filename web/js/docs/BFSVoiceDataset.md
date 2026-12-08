# BFS Voice Dataset

Turns voice recordings into training data for a voice LoRA: short clips, each with the text of what is said in it,
in one folder. The layout is the one VoxCPM Dataset Maker reads (`NAME_0001.wav` next to `NAME_0001.txt`).

## Wiring

```text
BFS Voice Files --audio--> Mel-Band RoFormer Sampler --vocals--> BFS Voice Dataset --dataset_folder--> VoxCPM Dataset Maker --> VoxCPM LoRA Trainer
        \--name---------------------------------------names--^
```

- `audio`: the `vocals` output of the separation node (not `instruments`). For recordings without music or noise,
  connect BFS Voice Files' `audio` directly.
- `names`: BFS Voice Files' `name`, so clips are named after their recording. Without it they are `audio_01_0001` ...
- `dataset_folder` goes to VoxCPM Dataset Maker's `audio_directory`.

## Inputs

| input | default | meaning |
|---|---|---|
| `output_folder` | `voice_dataset/my_voice` | Where the clips go. A plain name is created inside ComfyUI's `output` folder; a full path is used as it is. |
| `if_dataset_exists` | `replace` | See *The output folder* below. |
| `language` | `en` | Language spoken, as a Whisper code. With `auto` the language is heard for each clip first; the report says so when more than one was heard. Name the language when you know it. |
| `whisper_model` | `openai/whisper-large-v3-turbo` | The model that writes down what is said. Downloaded once into `ComfyUI/models/whisper` (about 1.6 GB). A folder path is used as it is. |
| `min_seconds` | 3 | Shortest clip to keep. |
| `max_seconds` | 12 | Longest clip. Lower it if training runs out of GPU memory. |
| `silence_db` | 35 | How much quieter than the voice a moment must be to count as a pause. |
| `keep_unbroken_seconds` | 0 (off) | Speech with no pause to cut at is kept whole, as one long clip, when it is no longer than this. More than `max_seconds`, at most 30. See *Speech with no pause*. |

## What it does to each recording

1. Mixes it to one channel and measures its level every 10 ms.
2. Finds the phrases: sound separated by pauses of 0.3 s or more.
3. Joins phrases into clips of `min_seconds` to `max_seconds`. A clip ends at a pause; a pause longer than one
   second is never inside a clip.
4. Speech longer than a clip may be is cut at a short pause. Speech with no pause at all is dropped, or kept whole
   when `keep_unbroken_seconds` allows it: nothing is ever cut in the middle of sound.
5. Keeps 0.1 s before the first sound and 0.2 s after the last, never more than 0.3 s of silence at either end.
6. Drops clips that are too short, distorted (recorded too loud), mostly silence, or too quiet.
7. Brings the speech of every clip to the same level, with one gain per clip.
8. Lets Whisper hear the finished clip, the very samples that are written to the file, and saves its text.
   Clips with no words, with a text far too short or long for their length, or where Whisper is unsure, are dropped.

Clips are saved as mono 16-bit WAV at the rate the audio arrives in (44.1 kHz after the separation node). The
trainer converts to its own rate itself.

## Outputs

| output | meaning |
|---|---|
| `dataset_folder` | The folder with the clips. |
| `report` | What was kept and dropped per recording, and why. Also saved as `bfs_voice_report.log`. |
| `preview` | Up to eight kept clips one after another, to listen to (90 seconds at most, so fewer when clips are long). |
| `clips` | Number of clips. One pass over them in training is this many steps. |

## Check the clips before training

Play the preview, read the report, and open a few `.txt` files next to their `.wav`.

- The separation node removes music and most sound that is not a voice. It **does not remove another voice**
  (a second person, a TV, singing in the music), room echo, or steady noise under the voice. Nothing here tells
  speakers apart: a clip with another voice in it trains into the LoRA. Delete the `.wav` and `.txt` of such clips.
- "pauses N dB below the voice" in the report says how quiet the pauses of a recording are after separation.
  Under 45 dB the report warns: background sound is left under the voice.
- Whisper tidies speech: it drops "um", repeated words, and writes numbers as digits. Fix small mistakes in the
  `.txt`, or delete the pair.
- After changing anything by hand, set `if_dataset_exists` to `keep`.

## Speech with no pause

A pause is a moment of 0.12 s or more that is at least `silence_db` dB quieter than the voice. Speech that is
longer than `max_seconds` and has no such moment cannot be cut without cutting into sound, so it is dropped. The
report lists it:

    recording  00:09.5-00:34.8  no pause to cut at (25.2 s), quietest moment 31 dB below the voice

"Quietest moment" is the quietest 0.12 s inside that speech, measured against the level of the voice. There are
two ways to use such speech:

- **Find pauses in it.** Set `silence_db` to that figure or lower (here 31 or less): that moment then counts as a
  pause. This changes every clip, because all shallower dips count as pauses too, and such a dip can sit inside a
  word. A figure under 20 means the voice never really stops there; `silence_db` cannot go that low.
- **Keep it whole.** Set `keep_unbroken_seconds` to a little more than the length shown (here 25.5). Every such
  stretch of up to that length becomes one long clip, from the pause before it to the pause after it. Longer
  stretches are still dropped. The length that counts is the one in the report: the 0.1 s and 0.2 s of room at
  the ends are given up when the clip would otherwise be too long.

With `keep_unbroken_seconds`:

- The other clips are exactly the ones made without it, under the same names. Clips kept whole get the numbers
  after them. The report lists them under "Kept whole", and `bfs_voice_dataset.json` marks them `"unbroken": true`.
- They pass the same checks as every clip. A stretch that was tried and dropped by a check is marked "tried whole"
  in the report.
- Read the `.txt` of each against its `.wav`, from the first word to the last. Whisper writes down 25 seconds of
  fast speech less surely than 8.
- Long clips need more GPU memory in training, and a step on one takes longer. VoxCPM's own guide allows clips of
  3 to 30 s; the trainer pack's guide says 3 to 10 s works best and warns of memory above 15 s. The trainer meets
  every clip once in its first pass (as many steps as there are clips), so a clip that does not fit stops the run
  early, not hours later. To be sure, train as many steps as there are clips (at least 100) before a long run.
- More clips with the same `max_steps` means fewer passes over each clip: 3000 steps are about 83 passes over 36
  clips and about 67 over 45. Compare more than one saved file by ear.
- The setting is used when the clips are made; with `if_dataset_exists` on `keep` nothing is cut. If you corrected
  the clips of a folder by hand, make the new set in another `output_folder`: `replace` stops at hand edits and
  `replace even if edited` discards them.

## The output folder

The node owns its folder. Besides the clips it writes `bfs_voice_dataset.json` (the list of what it wrote) and
`bfs_voice_report.log`.

| `if_dataset_exists` | what happens |
|---|---|
| `replace` | The clips of the last run are removed and new ones written. If you edited a text or a clip's audio, or deleted a clip since, the run stops and says so. |
| `keep` | The folder is used as it is. Nothing is cut, heard or written; the `audio` input is not needed. Choose this after checking the clips. The nodes before this one still run if they are connected and ComfyUI has not kept their result (after a restart, the whole separation): bypass them, or disconnect `audio`, when you only want to train. |
| `replace even if edited` | As replace, whatever you changed by hand. |

- The node deletes only clips (`.wav`, `.txt`) named in its own list, that list and its report, and its own
  unfinished work. Other files are left alone (for example `train.jsonl` from the Dataset Maker), also when a list
  names them.
- It refuses a folder that holds files it did not write, and it refuses to add new clips next to `.wav` or `.txt`
  files it does not know: they would be trained on together.
- The old clips stay whole until the new ones are complete, and are set aside in `.bfs_voice_old_...` inside the
  folder while the new ones move in. If anything fails they are put back, so a run that fails or keeps no clip
  changes nothing. If putting them back fails too, or ComfyUI is killed at that moment, that folder is left, the
  node says where it is and refuses the output folder until you moved the clips back or deleted it.
- Your recordings are only read. Pointing `output_folder` at the recordings is refused.

## Training with VoxCPM2: one setting to get right

In **VoxCPM Train Config** set `sample_rate` to **16000** when the base model is VoxCPM2. That node's default is
48000 and its help says to use 48000 for VoxCPM2, but 16000 is the rate the model listens at; 48000 is only the
rate it produces. With 48000 the training runs without any error on audio played three times too slow, and the
result is a slow, deep, useless voice. (For VoxCPM 1.5 the value is 44100.)

Leave `lora_rank` at 32 and `lora_alpha` at 16 in Train Config. VoxCPM TTS applies every LoRA as rank 32 with alpha 16,
whatever it was trained with: trained with alpha 32 it is applied at half strength, without any error.

The trainer learns from one clip per step, so it needs far more steps than there are clips. In the first real run
(36 clips, about 5 minutes of speech) 300 steps changed nothing one could hear, at 2000 the voice began to come
through, and 3000 was clearly better. Start with `max_steps` 3000, saving every 300 steps, and compare the saved files
by ear in VoxCPM TTS. In that run the loss printed in the log (one clip's, every ten steps) stayed between about
0.68 and 0.80 from the first step to the last, so it did not show how well the voice was learned. A loss of 0.0000
or NaN is another matter: that run is broken, stop it.

When comparing in VoxCPM TTS: choosing `lora_name` None does not switch off a LoRA that is already loaded, so restart
ComfyUI before listening to the model without one. More `steps` on that node gave cleaner speech.

## When it runs again

- With `replace`: when the audio or a setting changes. Queueing again with nothing changed does nothing, so a hand
  edit is never overwritten by accident. That also holds after you deleted the output folder by hand: change a
  setting (for example `output_folder`) to make the clips again.
- With `keep`: when a `.wav` or `.txt` in the folder changed, so the Dataset Maker and the trainer after it see
  your edits.
- Type the folder into the widget. A folder fed from another node cannot be watched before the run, so with `keep`
  this node and everything after it run again on every queue.

## Limits

- One speaker is assumed. See *Check the clips before training*.
- Recordings below 16 kHz are not used.
- A phrase longer than `max_seconds` with no pause in it is dropped ("no pause to cut at" in the report). Fluent
  speech can lose a third of a recording this way. Raise `max_seconds` (up to 30), or lower `silence_db` so that
  shallower dips count as pauses, and make the clips again (with `if_dataset_exists` on `replace`; on `keep`
  nothing is cut).
  Or keep such speech whole with `keep_unbroken_seconds`: see *Speech with no pause*.
