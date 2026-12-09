# BFS Voice Video

Writes a copy of a video with a new sound, for example the sound BFS Voice Join made. The picture is copied as it
is, not encoded again, so it loses nothing and a long video takes seconds. The video file itself is only read.

```text
BFS Voice Files (audio) -> ... -> BFS Voice Join (audio) -> BFS Voice Video (audio)
BFS Voice Files (name)  ----------------------------------> BFS Voice Video (name)
```

## Inputs

| input | default | meaning |
|---|---|---|
| `audio` | | The new sound for the video, for example BFS Voice Join's `audio`. |
| `folder` | `voice_in` | The folder the video is in. A name is looked up inside ComfyUI's input folder; a full path, or one that starts with `~` (the home folder), is used as it is. The same folder as in BFS Voice Files. |
| `name` | | The video's file name in that folder. Connect BFS Voice Files' `name`. A sound file handed on by BFS Voice Files is passed by: nothing is written for it. |
| `output_folder` | `voice_convert` | Where the new video is written, as `NAME_new_voice` with the video's ending. A name is created inside ComfyUI's output folder; a full path, or one that starts with `~` (the home folder), is used as it is. A file that is already there is never replaced: the new one gets a number. |

## Outputs

| output | meaning |
|---|---|
| `video_path` | The path of the video that was written; empty when the name was a sound file's. |

The node also shows the new video on itself when it lies inside ComfyUI's output folder.

## Good to know

- **The picture.** Every picture is copied as it is, and the time from each picture to the next stays: also in a
  video whose frame rate changes, and in one that was cut so that it begins between two whole pictures. Rotation,
  chapters and the title stay. A video that does not begin at 0 comes back beginning at 0, or a few hundredths of
  a second after it; the sound moves with the picture.
- **What is not copied.** The new sound is the video's only sound track. Other sound tracks and subtitles of the
  video are not copied; the console says how many were left out. What else a file holds can be lost or changed
  without a word: the language noted for the sound track is lost, and files attached to an mkv (fonts, a cover)
  are not kept as they were.
- **Sound and picture stay together.** When the video's own sound track starts later than the file, the new sound
  starts at the same moment. The sound must be this video's: as long as the video's own sound track, within one
  second (as long as the video, when it has no sound track). Another length stops the run. The length is the
  sound track's own, not the file's: a track that starts late, or ends before the picture does, counts as long
  as it is. A video whose length cannot be read from the file stops the run too. What the node cannot see is time
  missing inside the video's sound track (the sound dropped out for a moment while recording, as in some screen
  recordings and saved streams): the sound that was read has no gap there, so from that place on the new sound comes
  early by as much as is missing, and when more than a second is missing in all, the run stops and says the sound is
  not this video's.
- The new file is called `NAME_new_voice` with the video's ending in small letters (`SHOT.MP4` gives
  `SHOT_new_voice.mp4`). A file that is already there is never replaced: the next one is `NAME_new_voice_2`, and
  so on. `output_folder` must not be the folder the video is in: the new video would be read as one more
  recording the next time.
- It writes mp4, mov, m4v and mkv (sound as AAC) and webm (sound as Opus, at 48000 Hz). 256 kbit/s are asked for; as
  AAC a sound of one channel, or at a low sample rate, gets less. One or two channels are kept; more are written as
  one, the average of them. AAC takes only certain sample rates: a sound at another one is brought to the nearest of
  them (40000 Hz to 44100, anything above 96000 to 96000).
- A sound that goes above full scale is turned down as a whole, just far enough, all channels alike, and the
  console says by how much.
- A file is read as what its ending says. A file of another kind under a video's ending stops the run. An m4v
  that holds HEVC is not written: ffmpeg's writer for m4v does not take it, and the run stops with ffmpeg's own
  words. Give such a file the ending mp4.
- On Linux and macOS a name may hold a colon or a backslash; on Windows neither.
- A sound file among the recordings (wav, mp3, m4a, flac, ogg, opus, aac, wma) has no picture: the node writes
  nothing for it, says so in the console, and the run goes on with the next file.
- **ffmpeg.** The node runs the ffmpeg program of the machine ComfyUI runs on: the first one in the folders of its
  PATH, else the one of the `imageio-ffmpeg` package when that is installed. Without either the run stops and
  says so. Nothing in a workflow chooses the program. On Windows only a program file counts (`ffmpeg.exe`), not
  a batch file (`ffmpeg.bat`, `ffmpeg.cmd`): Windows runs a batch file through its command line, which would
  read signs in a folder name as commands. The folder ComfyUI was started in is not looked in. What the package
  names counts only as the full path of a file that is there.
- **What a workflow can reach.** `folder` and `output_folder` take a full path, as in BFS Voice Files and BFS Voice
  Dataset; a path from the home folder (`~`) and a name with `..` in it lead out of ComfyUI's folders as well,
  and on Windows a full path can name a folder on another machine (`\\machine\folder`), which ComfyUI's machine
  then goes to. A workflow you were given can so read a video from any folder ComfyUI may read, and write a new
  video into any folder it may write; the node makes that folder, and the folders above it, when they are not
  there. It cannot replace or change a file that is there, and the only file it writes is a video under the name
  `NAME_new_voice`.
- The file is written under another name (`.bfs_voice_video_...`) in the output folder and gets its name when it
  is whole, so a run that fails or is cancelled leaves no half-written video under the final name. Cancelling the
  run in ComfyUI ends ffmpeg; writing is stopped after 30 minutes. Three things can stay behind, to be deleted by
  hand: folders the node made for a run that then failed; the file under the other name, when another program held
  it open (the console names it then) or when ComfyUI itself was ended while ffmpeg wrote; and an empty file under
  the final name, when the finished video could not be given that name and the empty file could not be removed
  either.
- With several videos in the folder the node runs once for each, as BFS Voice Files hands them on.
