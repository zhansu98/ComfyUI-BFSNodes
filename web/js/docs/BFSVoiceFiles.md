# BFS Voice Files

Reads every recording of a folder and hands them on as a list, one item per file. The node after it (a vocal
separation node, or BFS Voice Dataset) then runs once per recording.

## Inputs

| input | default | meaning |
|---|---|---|
| `folder` | `voice_in` | Folder with the recordings. A plain name is looked up inside ComfyUI's `input` folder; a full path is used as it is. |
| `max_total_minutes` | 120 | Stops before loading when the files together are longer than this. |

## What is read

- wav, mp3, m4a, flac, ogg, opus, aac, wma, and the sound track of mp4, mov, mkv and webm videos.
- Only the files directly in the folder, in name order. Subfolders and other files are not read.
- Each file keeps its own sample rate and its one or two channels. More than two channels are mixed to one.
- The files are only read, never changed.

## Outputs

| output | meaning |
|---|---|
| `audio` | One item per recording. Connect to Mel-Band RoFormer Sampler's `audio`, or to BFS Voice Dataset's `audio` for recordings that are already clean. |
| `name` | The file name of each recording, in the same order. Connect to BFS Voice Dataset's `names`, so the clips are named after their recording. |

## When it runs again

When a file is added, removed or replaced in the folder, or a setting changes. Otherwise ComfyUI reuses the result.

Type the folder into the widget. A folder fed from another node cannot be watched before the run, so this node and
everything after it (the separation too) run again on every queue.

## Limits

- All recordings are held in memory at once: about 21 MB per minute, and about three times that with a separation
  node after this one. Two hours is the default limit; raise it only if the computer has the memory.
- A file that cannot be read stops the run with its name. Nothing is skipped silently.
- A file changed less than 30 seconds ago stops the run before anything is loaded: it may be still being copied
  (an upload that has not finished). Such a file reads without any error, only as far as it has arrived, and the
  rest of the recording would be missing without a word. Queue again when nothing in the folder has changed for 30
  seconds.
- Any file directly in the folder counts, not only the recordings: many tools copy under a temporary name and
  rename the file at the end. So a note saved in the folder a moment ago stops the run as well.
- What the check cannot see: a copy that stalls for more than 30 seconds, a copy started after the check (while
  the files are being read), and a drive whose clock differs from this computer's by more than 30 seconds. After
  copying new recordings, compare the length of each file with the console line of this node, or with the `in`
  column of BFS Voice Dataset's report.
- A folder filled by another node on every queue stops every time, because its files are always new. Fill the
  folder before the run.
- A file recorded too loud (many samples at full scale) gets a line in the console: listen for distortion in its
  clips.
