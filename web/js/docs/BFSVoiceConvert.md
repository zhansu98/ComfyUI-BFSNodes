# BFS Voice Convert

Gives speech another voice, with a voice trained in [Applio](https://github.com/IAHispano/Applio) (RVC). What is
said, its melody and its timing stay; the voice becomes the trained one. Put it after BFS Voice Pick and before
BFS Voice Join.

Applio is not part of this node pack and is not loaded into ComfyUI. You install it yourself, in a folder and a
Python of its own, and train the voice there. The node runs Applio's command line as a separate program: once for
a sound of up to 30 s, once for every piece of a longer one, and reads the sound files it writes.

## What must be there

**Where Applio is.** The node does not take the folder from the workflow, because a workflow you were given
could then start any program on your machine. It reads the environment variable `BFS_APPLIO_FOLDER` of ComfyUI.
Set it to the folder Applio is installed in (the one with `core.py`) and start ComfyUI again. On Linux and macOS,
when it is not set, the node looks in `/workspace/vc_test/applio`. The report names the folder that was used.

| in the Applio folder | what it is |
|---|---|
| `core.py` | Applio's command line. |
| `.venv/bin/python` (Linux), or on Windows `.venv/Scripts/python.exe` or `env/python.exe` (what Applio's own installer makes) | Applio's own Python. |
| `logs/NAME/NAME_150e_19800s.pth` | A trained voice: the name, the epochs, the steps. Files beginning with `G_` or `D_` are training state, not a voice. |
| `logs/NAME/NAME.index` | The voice's index file (not needed with `index_rate` 0). |
| `logs/NAME/f0_voiced/` | The pitch of the training clips, written by Applio's training. Only read when `new_voice_hz` is 0. |

The node was written against Applio at commit `804d930`. If a later Applio changes its options, the run stops with
Applio's own message. What the node cannot see is an Applio that cuts shorter sound by itself. That version cuts
only sound above 32 s, which is why the node hands it 30 s at most; with an Applio that cuts earlier, speech inside
a piece can come back a hundredth of a second early for every cut Applio makes there, and no message says so.

## Inputs

| input | default | meaning |
|---|---|---|
| `audio` | | The speech to convert, for example BFS Voice Pick's `voice`. Where it is silent the result can hold faint noise; BFS Voice Join takes that out again. |
| `voice` | | Name of the trained voice: its folder inside the Applio folder's `logs`. Empty: the only voice there. With more than one the run stops and lists them. |
| `voice_file` | | Empty: the voice file trained longest. Or one file name from the voice's folder, to hear the voice after fewer epochs. |
| `pitch_shift` | `to the new voice` | `to the new voice`: the speech is moved up or down by whole semitones so that its middle pitch lands on the new voice's. `semitones`: moved by the number you set. |
| `new_voice_hz` | 0 | The middle pitch of the new voice in Hz. 0: read from the pitch files of the voice's training clips. Used with `to the new voice`. |
| `semitones` | 0 | Semitones up (+) or down (-); 12 is one octave. Used with `semitones`. |
| `index_rate` | 0.5 | How much the voice's index file is used. Higher: closer to the new voice, but noise in the training clips comes through more. 0: not used, and the index file need not be there. |
| `protect` | 0.33 | Keeps consonants and breaths from being changed too much. Lower protects more; 0.5 switches it off. |
| `max_minutes` | 30 | The whole conversion, all pieces of a long sound together, is stopped when it takes longer than this. |

## Outputs

| output | meaning |
|---|---|
| `audio` | The same speech in the new voice: one channel, at the voice's own rate (48000 for a 48 kHz voice), as long as the input. |
| `report` | The voice file and index used, the pitch found and the shift, how long it took, and for a long sound into how many pieces it was cut. |

## Good to know

- **Pitch.** RVC keeps the pitch of the speech it is given. A voice sounds like itself only near the pitch it was
  trained at, so the speech is moved there first. The report says what was measured, for example
  `the speech is around 220 Hz, the new voice around 330 Hz (from the voice's training clips): 7 semitones up`.
  Too high or too low by ear: choose `semitones` and set the number yourself.
- The shift is one number for the whole sound. Give the node one voice at a time (BFS Voice Pick does that); two
  voices far apart cannot both be put right by one shift.
- With too little speech with a pitch (under 0.3 s) the sound is not shifted, and the report says so.
- The pitch is followed with Applio's `rmvpe` method.
- **The index.** Applio converts without the index, and without any error, when it cannot find or read it. The
  node stops instead: when the index file is missing (and `index_rate` is above 0), when Applio says it could not
  read it, and when the path of the index holds the word 'trained' (Applio then looks for another file). The report
  names the index that was used.
- **The embedder.** A voice sounds right only with the embedder it was trained with. Applio notes it in
  `model_info.json` in the voice's folder, and the node passes it on. A voice trained with an embedder of your own
  stops the run. If the file is missing, cannot be read or names no embedder, Applio's usual embedder (contentvec)
  is used; a voice trained with another one then sounds wrong.
- Applio can fail and still end as if all were well. The node judges by the sound file: none, one of another
  length, or silence where there was speech stops the run, with Applio's last lines in the message. Everything
  Applio prints is in the ComfyUI console, marked `Voice Convert |`.
- **Long sound.** Applio cuts a sound longer than about half a minute into parts by itself, and what follows such
  a cut can come back a hundredth of a second early, which adds up over minutes. So the node cuts first: pieces of
  at most 30 s, at a silence where there is one, else at the quietest moment, and each piece is converted alone
  and put back exactly where it was. The report says how many pieces there were and where it had to cut without
  a silence of more than 0.2 s; listen there if something sounds wrong. Applio starts once for every piece and
  loads its models every time, so a long video takes a while: raise `max_minutes` when the run stops for that.
- **How long it takes.** After the first piece of a long sound the console says how long that piece took and how
  long all pieces take at that pace, beside `max_minutes`. From the fourth piece on the node looks before every
  piece whether the pieces that are left fit into the time that is left, each counted at the time of the fastest
  piece so far (a shorter piece as shorter); while fewer than seven pieces are done, at only four fifths of that
  time. When they do not fit, it starts no further piece and stops there, and names a value to set when there is
  one: what all pieces take at the pace so far, and a quarter more, up to 180, the most `max_minutes` can be set to.
  Both are judged from the pieces that are done, and both can be wrong. If the pieces to come are faster than every
  piece so far, a run that would have fitted is stopped. If they are longer than the pieces done, the stop can come
  late or not at all, and the value named can be too low: the next run may then stop again, or work to the end of
  `max_minutes`. A sound of fewer than four pieces is never stopped early. The pieces converted before a stop are
  not kept.
- Silence does not always stay silent. Applio turns silence into faint noise or a low held tone. BFS Voice Join
  takes it out again, because it lets the new voice through only where the old one was picked; you hear it only
  when you play this node's `audio` by itself. Two things do stay silent: a sound that is silent altogether
  (Applio is not run), and in a sound longer than 30 s the silence between two pieces (it is not given to Applio).
- Before Applio starts, ComfyUI is asked to free memory on the graphics card: Applio is a program of its own and
  needs some.
- Cancelling the run in ComfyUI ends Applio as well. The files handed to Applio and written by it are in a
  folder of their own inside ComfyUI's temp folder and are removed afterwards. One thing is kept: the node has
  Applio keep its settings file (`config.json`) in a folder `applio-config` beside the Applio folder, not in
  your home folder, so that settings saved there by another use of Applio change nothing here. Applio makes that
  folder at its first run; it is small and stays.
- **What is named.** The report, the messages and the console name the Applio folder, the voice and its files,
  and the last lines Applio printed. A preview node keeps the text it shows, so a workflow saved after a run can
  carry the report with these names: look before you pass the workflow on. Applio is started with ComfyUI's
  environment (what belongs to ComfyUI's own Python is left out), so whatever is set there, access tokens too,
  is there for Applio.
- A voice trained further under the same file name is noticed: the node runs again when the voice file or the
  index has changed. Not when `voice`, `voice_file` or `index_rate` come from another node: then change any
  setting of this node to convert anew.
- A sound of several channels is converted as their average.
- Wind or music under the speech is converted with it and comes out as noise or a held tone. Separate the voice
  first (Mel-Band RoFormer), and turn the wind down in BFS Voice Join.
