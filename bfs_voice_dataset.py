"""Voice dataset nodes: from a folder of recordings to short clips with their texts, ready for a voice LoRA.

BFS Voice Files reads every recording of a folder (one list item per file, so a separation node runs once per
file). BFS Voice Dataset takes the voice tracks, cuts them at pauses into clips of a few seconds, levels them,
writes down what is said in each with Whisper, and saves NAME_0001.wav + NAME_0001.txt into one folder it owns:
the layout VoxCPM Dataset Maker (ComfyUI-VoxCPM) reads.

Nothing here imports another node pack. PyAV, torchaudio, transformers and ComfyUI itself are imported inside
functions, so the pack loads without them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import time
import uuid
import wave as wave_file

import numpy as np
import torch

MEDIA_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mov", ".mkv", ".webm")

FRAME_S = 0.020             # energy frame
HOP_S = 0.010               # and its step
TOP_QUANTILE = 0.999        # the loudest moments of a recording (a few stray peaks left out)
VOICE_RANGE_DB = 30.0       # frames within this of the loudest are the voice; the rest is pause or background
REF_QUANTILE = 0.95         # the "voice level": this share of the voice frames is at or below it
MIN_VOICE_DB = -50.0        # loudest moments below this: no usable voice in the file
ABS_FLOOR_DB = -60.0        # the pause threshold never goes below this
MIN_PAUSE_S = 0.30          # a gap this long separates two phrases
MIN_SPEECH_S = 0.15         # shorter sound between pauses is a click, not speech
SHORT_PAUSE_S = 0.12        # smallest gap an over-long phrase may be cut at
SENTENCE_PAUSE_S = 0.60     # a clip that is long enough ends at a gap this long
LONG_PAUSE_S = 1.00         # a clip never contains a gap longer than this
PAD_HEAD_S = 0.10           # kept before the first sound
PAD_TAIL_S = 0.20           # and after the last
MAX_EDGE_SILENCE_S = 0.30   # hard limit on silence at either end (VoxCPM's guide: under 0.5 s at the end)
FADE_S = 0.010              # linear fade at both ends
TARGET_RMS_DB = -20.0       # level of the speech parts after levelling
PEAK_CEILING_DB = -1.0      # no sample above this
MAX_GAIN_DB = 30.0          # more gain than this: too quiet, dropped
CLIP_LEVEL = 0.999          # a sample at full scale
CLIP_FRACTION = 0.001       # more than this share of them: distorted, dropped
MIN_SPEECH_RATIO = 0.5      # less than half of the clip is sound: dropped
MIN_CHARS_PER_S = 1.5       # text length per second outside this range: dropped
MAX_CHARS_PER_S = 35.0
MIN_CONFIDENCE = -1.0       # mean log-probability of the text (Whisper's own threshold)
PCM_SCALE = 32767
MIN_SAMPLE_RATE = 16000
COPYING_S = 30.0            # a file changed less than this long ago may still be arriving (an upload, a copy)
QUIET_PAUSES_DB = 45.0      # pauses less than this below the voice: background is left, the report warns

MANIFEST = "bfs_voice_dataset.json"
REPORT = "bfs_voice_report.log"
BUILDING = ".bfs_voice_building_"      # the new clips while a run works
HOLDING = ".bfs_voice_old_"            # the old clips while the new ones move in
LIMITS = {"min_seconds": (1.0, 15.0), "max_seconds": (4.0, 30.0), "silence_db": (20.0, 60.0), "keep_unbroken_seconds": (0.0, 30.0)}
MADE_BY = "BFS Voice Dataset"
MODE_REPLACE, MODE_KEEP, MODE_FORCE = "replace", "keep", "replace even if edited"
MODES = (MODE_REPLACE, MODE_KEEP, MODE_FORCE)
PREVIEW_CLIPS, PREVIEW_GAP_S, PREVIEW_MAX_S = 8, 0.4, 90.0
DROPPED_SHOWN = 40

one = lambda v: v[0] if isinstance(v, (list, tuple)) and v else v     # ComfyUI: a list, or (None,) for a linked input


# ---------------------------------------------------------------- ComfyUI and the clock, behind functions tests replace

def _comfy_dirs() -> tuple[str, str, str]:
    """(input, output, models) folders of this ComfyUI."""
    import folder_paths
    return folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.models_dir


class _NoBar:
    def update(self, n):
        pass


def _progress(total: int):
    try:
        from comfy.utils import ProgressBar
    except Exception:
        return _NoBar()
    return ProgressBar(max(1, int(total)))


def _now() -> float:
    """The clock; tests replace it."""
    return time.time()


def _check_interrupt() -> None:
    try:
        import comfy.model_management as mm
    except Exception:
        return
    mm.throw_exception_if_processing_interrupted()


# ---------------------------------------------------------------- small helpers

def clock(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    return f"{s // 60}:{s % 60:02d}"


def stamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def spoken(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    return f"{s // 60} min {s % 60} s" if s >= 60 else f"{s} s"


def resolve_folder(text, base: str) -> str:
    """A plain name is looked up inside `base`; a full path is used as it is. Quotes and spaces around it go."""
    p = os.path.expanduser(str(text or "").strip().strip("\"'").strip())
    if not p:
        return ""
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(base, p))


def list_media(folder: str) -> list[str]:
    """The media files directly in the folder, in name order."""
    names = [n for n in os.listdir(folder)
             if n.lower().endswith(MEDIA_EXTENSIONS) and os.path.isfile(os.path.join(folder, n))]
    return sorted(names, key=lambda n: (n.casefold(), n))


def folder_stamp(folder: str, names: list[str]) -> str:
    h = hashlib.sha256(os.path.abspath(folder).encode("utf-8"))
    for n in names:
        try:
            st = os.stat(os.path.join(folder, n))
            h.update(f"|{n}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
        except OSError:
            h.update(f"|{n}|gone".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------- reading recordings

def media_seconds(path: str) -> float:
    """Length from the file's header; 0 when the header does not say."""
    import av
    try:
        with av.open(path) as container:
            if container.streams.audio:
                stream = container.streams.audio[0]
                if stream.duration and stream.time_base:
                    return max(0.0, float(stream.duration * stream.time_base))
            if container.duration:
                return max(0.0, container.duration / av.time_base)
    except Exception:
        pass
    return 0.0


def still_copying(folder: str, now: float) -> list[str]:
    """The files directly in the folder that were last changed less than COPYING_S from `now`, in name order.

    A recording that is still arriving reads without any error, as far as it has come, so only its length would
    tell. Every file counts, not only the recordings: many tools copy under another name ('.a.mp3.Xy12Ab',
    'a.mp3.filepart') and rename at the end, and until then the recording is simply not there. Folders do not count.
    Either side of `now` counts: the clock of a network drive may run ahead. A date far ahead is a wrong date, not
    a copy, and never blocks."""
    try:
        names = sorted(os.listdir(folder), key=lambda n: (n.casefold(), n))
    except OSError:
        return []                   # no such folder: the reader says so
    fresh = []
    for n in names:
        try:
            st = os.stat(os.path.join(folder, n))
        except OSError:
            continue                # gone meanwhile (a temporary name that was renamed): the next look sees the new one
        if stat.S_ISREG(st.st_mode) and abs(now - st.st_mtime) < COPYING_S:
            fresh.append(n)
    return fresh


def read_audio(path: str) -> tuple[torch.Tensor, int]:
    """The first sound track of a file as float32 [channels, samples] at the file's own rate (one or two channels;
    more are averaged to one). The file is only read."""
    import av
    name = os.path.basename(path)
    try:
        container = av.open(path)
    except Exception as e:
        raise ValueError(f"BFS Voice Files: '{name}' cannot be read: {e}") from e
    with container:
        if not container.streams.audio:
            raise ValueError(f"BFS Voice Files: '{name}' has no sound track.")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp")     # float planes; rate and channels stay the file's
        parts, rate = [], 0
        try:
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    parts.append(out.to_ndarray())
                    rate = rate or int(out.sample_rate)
            for out in resampler.resample(None):
                parts.append(out.to_ndarray())
                rate = rate or int(out.sample_rate)
        except Exception as e:
            raise ValueError(f"BFS Voice Files: '{name}' cannot be read: {e}") from e
    if not parts or not rate:
        raise ValueError(f"BFS Voice Files: '{name}' has no sound in it.")
    wave = torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32, copy=False))
    if wave.shape[0] > 2:
        wave = wave.mean(0, keepdim=True)
    return wave, rate


def loud_share(wave: torch.Tensor) -> float:
    return float((wave.abs() >= CLIP_LEVEL).float().mean()) if wave.numel() else 0.0


class BFSVoiceFiles:
    """Reads every recording of a folder: one list item per file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder": ("STRING", {"default": "voice_in", "tooltip": "Folder with your recordings: wav, mp3, m4a, flac, ogg, opus, aac, or the sound of mp4, mov, mkv, webm videos. A plain name is looked up inside ComfyUI's input folder; a full path is used as it is. Only the files directly in the folder are read, in name order. The files are only read, never changed. A file changed less than 30 seconds ago stops the run: it may still be copying."}),
            "max_total_minutes": ("INT", {"default": 120, "min": 1, "max": 1440, "tooltip": "Stops before loading when the files together are longer than this. All files are held in memory at once: about 21 MB per minute, three times that with a separation node after this one."}),
        }}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "name")
    OUTPUT_IS_LIST = (True, True)
    OUTPUT_TOOLTIPS = ("One item per recording, in name order. Connect to a separation node (Mel-Band RoFormer Sampler), or to BFS Voice Dataset directly for clean recordings.",
                       "The file name of each recording, in the same order. Connect to BFS Voice Dataset's names.")
    FUNCTION = "load"
    CATEGORY = "BFS/voice"
    DESCRIPTION = "Reads every recording of a folder (audio files, or the sound of videos) as a list, one item per file, so the nodes after it run once per recording."

    @staticmethod
    def _folder(folder) -> str:
        return resolve_folder(one(folder), _comfy_dirs()[0])

    @classmethod
    def VALIDATE_INPUTS(cls, folder=None):       # named inputs only: with **kwargs ComfyUI skips its own range checks
        if one(folder) is None:
            return True
        path = cls._folder(folder)
        if not path or not os.path.isdir(path):
            return f"BFS Voice Files: the folder '{path or one(folder)}' does not exist. Create it and put your recordings in it."
        if not list_media(path):
            return f"BFS Voice Files: no recording in '{path}' (looked for {', '.join(e[1:] for e in MEDIA_EXTENSIONS)})."
        return True

    @classmethod
    def IS_CHANGED(cls, folder=None, max_total_minutes=None, **_):
        if one(folder) is None:                 # fed by a link: the folder cannot be watched before the run
            return float("nan")                 # (a new one each time: ComfyUI compares the object)
        path = cls._folder(folder)
        names = list_media(path) if path and os.path.isdir(path) else []
        return folder_stamp(path, names) + f"|{one(max_total_minutes)}"

    def load(self, folder, max_total_minutes=120):
        path = self._folder(folder)
        if not path or not os.path.isdir(path):
            raise ValueError(f"BFS Voice Files: the folder '{path or folder}' does not exist.")
        names = list_media(path)
        if not names:
            raise ValueError(f"BFS Voice Files: no recording in '{path}'.")
        fresh = still_copying(path, _now())
        if fresh:
            who = f"'{fresh[0]}' was" if len(fresh) == 1 else f"'{fresh[0]}' and {len(fresh) - 1} more were"
            raise ValueError(f"BFS Voice Files: {who} changed less than {COPYING_S:g} seconds ago and may still be copying. "
                             f"Nothing was loaded. Queue again when nothing in the folder has changed for {COPYING_S:g} seconds.")
        total = sum(media_seconds(os.path.join(path, n)) for n in names)
        if total > int(max_total_minutes) * 60:
            raise ValueError(f"BFS Voice Files: the {len(names)} recordings in '{path}' are {clock(total)} long together, more than max_total_minutes ({int(max_total_minutes)}). "
                             f"Nothing was loaded. Use fewer files per run, or raise the limit if this computer has the memory.")
        bar = _progress(len(names))
        audios, loaded = [], 0.0
        for i, n in enumerate(names):
            _check_interrupt()
            wave, rate = read_audio(os.path.join(path, n))
            loaded += wave.shape[1] / rate
            if loaded > int(max_total_minutes) * 60:        # a file whose header did not say how long it is
                raise ValueError(f"BFS Voice Files: the recordings in '{path}' are longer together than max_total_minutes "
                                 f"({int(max_total_minutes)}); reached at '{n}'. Use fewer files per run, or raise the limit.")
            print(f"[BFSNodes] Voice Files: {i + 1}/{len(names)} {n}, {clock(wave.shape[1] / rate)}, {rate} Hz, {wave.shape[0]} ch")
            if loud_share(wave) > CLIP_FRACTION:
                print(f"[BFSNodes] Voice Files: '{n}' was recorded too loud (many samples at full scale); listen for distortion in its clips.")
            audios.append({"waveform": wave.unsqueeze(0), "sample_rate": rate})
            bar.update(1)
        return (audios, names)


# ---------------------------------------------------------------- cutting

def runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """(start, end, value) of each run of equal values, end exclusive."""
    n = len(mask)
    if not n:
        return []
    change = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    return [(int(s), int(e), bool(mask[s])) for s, e in zip(starts, ends)]


def frame_levels(x: torch.Tensor, rate: int) -> tuple[np.ndarray, int, int]:
    """Mean power of each 20 ms frame, every 10 ms -> (power, frame length, step) in samples."""
    frame, hop = max(1, round(rate * FRAME_S)), max(1, round(rate * HOP_S))
    if x.numel() < frame:
        return np.zeros(0, dtype=np.float64), frame, hop
    power = torch.nn.functional.avg_pool1d((x.float() ** 2)[None, None], frame, hop)[0, 0]
    return power.double().numpy(), frame, hop


def find_phrases(raw: np.ndarray, hop_s: float = HOP_S) -> list[tuple[int, int]]:
    """Sounding frames -> phrases (frame ranges): pauses shorter than MIN_PAUSE_S between two sounds belong to the
    phrase, sounds shorter than MIN_SPEECH_S are clicks."""
    mask = raw.copy()
    all_runs = runs(mask)
    for k, (s, e, on) in enumerate(all_runs):
        if not on and 0 < k < len(all_runs) - 1 and (e - s) * hop_s < MIN_PAUSE_S:
            mask[s:e] = True
    for s, e, on in runs(mask):
        if on and (e - s) * hop_s < MIN_SPEECH_S:
            mask[s:e] = False
    return [(s, e) for s, e, on in runs(mask) if on]


def split_long(raw: np.ndarray, phrase: tuple[int, int], max_core: int, min_len: int, hop_s: float = HOP_S):
    """A phrase longer than a clip may be -> (pieces, discarded stretches), all frame ranges. It is cut only at a
    pause of SHORT_PAUSE_S or more; a stretch without one is discarded, never cut inside sound."""
    f0, f1 = phrase
    if f1 - f0 <= max_core:
        return [(f0, f1)], []
    gaps = [(f0 + s, f0 + e) for s, e, on in runs(raw[f0:f1]) if not on and (e - s) * hop_s >= SHORT_PAUSE_S]
    pieces, gone, cur = [], [], f0
    while f1 - cur > max_core:
        near = [g for g in gaps if cur < g[0] <= cur + max_core]
        far = [g for g in near if g[0] >= cur + min_len]
        if far:
            cut = max(far, key=lambda g: (g[1] - g[0], g[0]))       # the longest pause, the latest of equals
        elif near:
            cut = max(near, key=lambda g: g[0])
        else:
            after = [g for g in gaps if g[0] > cur + max_core]
            if not after:
                gone.append((cur, f1))
                cur = f1
                break
            gone.append((cur, after[0][0]))
            cur = after[0][1]
            continue
        pieces.append((cur, cut[0]))
        cur = cut[1]
    if cur < f1:
        pieces.append((cur, f1))
    return pieces, gone


def group_units(timeline: list[tuple[int, int, bool]], max_core: int, min_seconds: float, hop_s: float = HOP_S):
    """Units (start, end, discarded) in order -> clips, each a list of units. A clip ends at a pause over
    LONG_PAUSE_S, before it would get longer than a clip may be, at a sentence pause once it is long enough, and
    before a discarded stretch."""
    clips, cur = [], []
    for s, e, discarded in timeline:
        if discarded:
            if cur:
                clips.append(cur)
            cur = []
            continue
        if cur:
            gap = (s - cur[-1][1]) * hop_s
            span = (cur[-1][1] - cur[0][0]) * hop_s
            if gap > LONG_PAUSE_S or e - cur[0][0] > max_core or (span >= min_seconds and gap >= SENTENCE_PAUSE_S):
                clips.append(cur)
                cur = []
        cur.append((s, e))
    if cur:
        clips.append(cur)
    return clips


def quietest_moment(db: np.ndarray, ref: float) -> float:
    """How far below the voice level `ref` the quietest moment of a stretch is, in dB: of every run of as many
    frames as a pause needs (SHORT_PAUSE_S), the one whose loudest frame is the quietest. A stretch shorter than
    that is one run. A silence_db of this figure or lower makes that moment a pause."""
    n = round(SHORT_PAUSE_S / HOP_S)
    if len(db) < n + 1:
        peak = float(db.max())
    else:
        peak = float(np.lib.stride_tricks.sliding_window_view(db, n).max(axis=1).min())
    return max(0.0, ref - peak)


def cut_recording(wave: torch.Tensor, rate: int, *, min_seconds: float, max_seconds: float, silence_db: float,
                  keep_unbroken_seconds: float = 0.0) -> dict:
    """One recording [channels, samples] -> the clips it may give. Returns {"seconds", "speech", "pause_db", "note",
    "candidates": [{"start", "end" (samples), "audio" (mono float, as recorded), "rms_db"}],
    "dropped": [{"start", "end" (seconds), "reason"}], "formed": clips formed, "discarded": stretches without a pause}.

    Speech without a pause to cut at ("discarded") is kept whole as one clip when it is no longer than
    keep_unbroken_seconds (0: off). Such clips come after the others in "candidates" and carry "unbroken": True and
    "quietest_db"; a stretch dropped as "no pause to cut at" carries "quietest_db" (see quietest_moment), and one that
    was tried whole and dropped by a check carries both."""
    x = wave.float().mean(0) if wave.dim() > 1 else wave.float()
    total = x.numel()
    out = {"seconds": total / rate if rate else 0.0, "speech": 0.0, "pause_db": None, "note": "", "candidates": [],
           "dropped": [], "formed": 0, "discarded": 0}
    if rate < MIN_SAMPLE_RATE:
        out["note"] = "sample rate below 16 kHz"
        return out
    if not bool(torch.isfinite(x).all()):
        out["note"] = "the sound holds values that are not numbers (a broken file or a failed separation)"
        return out
    power, frame, hop = frame_levels(x, rate)
    if not len(power):
        out["note"] = "no usable voice (too short)"
        return out
    db = 10.0 * np.log10(power + 1e-10)
    top = float(np.quantile(db, TOP_QUANTILE))
    if top < MIN_VOICE_DB:
        out["note"] = "no usable voice (too quiet)"
        return out
    ref = float(np.quantile(db[db > top - VOICE_RANGE_DB], REF_QUANTILE))    # of the voice, however little of it there is
    thr = max(ref - float(silence_db), ABS_FLOOR_DB)
    raw = db > thr
    phrases = find_phrases(raw)
    if not phrases:
        out["note"] = "no usable voice (nothing long enough to be speech)"
        return out
    out["speech"] = sum(e - s for s, e in phrases) * HOP_S
    inside = np.zeros(len(db), dtype=bool)
    for s, e in phrases:
        inside[s:e] = True
    if (~inside).any():
        out["pause_db"] = ref - float(np.median(db[~inside]))

    max_core = int((max_seconds - PAD_HEAD_S - PAD_TAIL_S) / HOP_S) - 1    # N frames cover N steps and one more
    timeline = []
    for phrase in phrases:
        pieces, gone = split_long(raw, phrase, max_core, int(min_seconds / HOP_S))
        timeline += [(s, e, False) for s, e in pieces] + [(s, e, True) for s, e in gone]
    timeline.sort()
    first = lambda f: f * hop                                   # first sample of a frame
    last = lambda f: min(total, (f - 1) * hop + frame)          # end of the last frame of a range (exclusive)
    bounds = [(first(s), last(e)) for s, e, _ in timeline]      # every sound, kept or not: clips stop short of them
    limit = int(keep_unbroken_seconds * rate)                   # the longest clip kept whole, in samples (0: off)
    whole = []                                                  # clips kept whole: after the others, so no name moves
    for s, e, discarded in timeline:
        if discarded:
            out["discarded"] += 1
            core0, core1 = first(s), last(e)
            quiet = quietest_moment(db[s:e], ref)
            reach = total if e == len(db) else core1            # the last samples of a file (under one step) are in no frame
            if limit <= 0 or reach - core0 > limit:
                out["dropped"].append({"start": core0 / rate, "end": core1 / rate, "reason": "no pause to cut at", "quietest_db": quiet})
                continue
            core1 = reach                                       # a clip kept whole ends at the end of the file then
            # the bounds of an ordinary clip: it may touch a neighbour's clip, never share a sample with it
            before = max([b for a, b in bounds if b <= core0], default=None)
            after = min([a for a, b in bounds if a >= core1], default=None)
            start = max(core0 - int(PAD_HEAD_S * rate), 0 if before is None else (before + core0 + 1) // 2, 0)
            end = min(core1 + int(PAD_TAIL_S * rate), total if after is None else (core1 + after) // 2, total)
            over = (end - start) - limit                        # too long with its room: the room at the end goes first
            if over > 0:
                tail = min(over, end - core1)
                end -= tail
                start += over - tail
            f_lo, f_hi = start // hop, min(len(raw), -(-end // hop))
            on = np.flatnonzero(raw[f_lo:f_hi]) + f_lo
            clip = x[start:end]
            mark = {"unbroken": True, "quietest_db": quiet}
            if loud_share(clip) > CLIP_FRACTION:
                out["dropped"].append({"start": start / rate, "end": end / rate, "reason": "distorted (clipped)", **mark})
            elif len(on) / max(1, f_hi - f_lo) < MIN_SPEECH_RATIO:
                out["dropped"].append({"start": start / rate, "end": end / rate, "reason": "mostly silence", **mark})
            else:
                whole.append({"start": start, "end": end, "audio": clip,
                              "rms_db": 10.0 * math.log10(float(power[on].mean()) + 1e-10), **mark})
    edge = int(MAX_EDGE_SILENCE_S * rate)
    for units in group_units(timeline, max_core, min_seconds):
        out["formed"] += 1
        core0, core1 = first(units[0][0]), last(units[-1][1])
        before = max([b for a, b in bounds if b <= core0], default=None)
        after = min([a for a, b in bounds if a >= core1], default=None)
        start = max(core0 - int(PAD_HEAD_S * rate), 0 if before is None else (before + core0 + 1) // 2, 0)
        end = min(core1 + int(PAD_TAIL_S * rate), total if after is None else (core1 + after) // 2, total)
        f_lo, f_hi = start // hop, min(len(raw), -(-end // hop))
        on = np.flatnonzero(raw[f_lo:f_hi]) + f_lo
        drop = lambda reason: out["dropped"].append({"start": start / rate, "end": end / rate, "reason": reason})
        if not len(on):
            drop("mostly silence")
            continue
        sound0, sound1 = first(int(on[0])), last(int(on[-1]) + 1)
        if sound0 - start > edge:                               # by construction this does nothing: the guarantee
            start = sound0 - edge
        if end - sound1 > edge:
            end = sound1 + edge
        seconds = (end - start) / rate
        clip = x[start:end]
        if seconds < min_seconds:
            drop("too short")
        elif seconds > max_seconds:
            drop("too long")
        elif loud_share(clip) > CLIP_FRACTION:
            drop("distorted (clipped)")
        elif len(on) / max(1, f_hi - f_lo) < MIN_SPEECH_RATIO:
            drop("mostly silence")
        else:
            out["candidates"].append({"start": start, "end": end, "audio": clip,
                                      "rms_db": 10.0 * math.log10(float(power[on].mean()) + 1e-10)})
    out["candidates"] += whole
    return out


def level_clip(audio: torch.Tensor, rms_db: float, rate: int):
    """One gain for the whole clip (speech parts to TARGET_RMS_DB, peak under PEAK_CEILING_DB), a short fade at both
    ends, 16-bit samples. -> int16 tensor, or None when the clip is too quiet to raise."""
    gain = TARGET_RMS_DB - rms_db
    if gain > MAX_GAIN_DB:
        return None
    peak = float(audio.abs().max())
    if peak > 0:
        gain = min(gain, PEAK_CEILING_DB - 20.0 * math.log10(peak))
    y = audio.double() * (10.0 ** (gain / 20.0))
    n = min(int(FADE_S * rate), y.numel() // 2)
    if n > 0:
        ramp = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
        y[:n] *= ramp
        y[-n:] *= ramp.flip(0)
    return torch.round(y.clamp(-1.0, 1.0) * PCM_SCALE).to(torch.int16)


def text_problem(text: str, seconds: float, confidence) -> str:
    if not any(c.isalnum() for c in text):
        return "no words heard"
    if not MIN_CHARS_PER_S <= len(text) / max(seconds, 1e-6) <= MAX_CHARS_PER_S:
        return "text does not fit the clip length"
    if confidence is not None and confidence < MIN_CONFIDENCE:
        return "unsure what is said"
    return ""


# ---------------------------------------------------------------- the output folder

def safe_prefix(name: str) -> str:
    stem = os.path.splitext(os.path.basename(str(name)))[0]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:60].strip("_") or "audio"


def unique_prefixes(names: list[str]) -> list[str]:
    seen, out = set(), []
    for name in names:
        base, p, k = safe_prefix(name), "", 1
        p = base
        while p.casefold() in seen:
            k += 1
            p = f"{base}_{k}"
        seen.add(p.casefold())
        out.append(p)
    return out


def file_sha1(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def name_key(name: str) -> str:
    """How the file system tells names apart: case does not count on Windows, it does on Linux."""
    return os.path.normcase(name)


def bare_name(name) -> bool:
    """A file name and nothing else."""
    return (isinstance(name, str) and bool(name) and name not in (".", "..") and name == os.path.basename(name)
            and not any(c in name for c in "/\\:"))


def may_take(name) -> bool:
    """What this node may move out of its folder: a clip (.wav or .txt), its list and its report. Nothing else,
    whatever a list names."""
    return bare_name(name) and (name.lower().endswith((".wav", ".txt")) or name in (MANIFEST, REPORT))


def read_manifest(folder: str):
    try:
        with open(os.path.join(folder, MANIFEST), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("made_by") != MADE_BY or data.get("format") != 1:
        return None
    if not isinstance(data.get("clips"), list) or not all(isinstance(c, dict) for c in data["clips"]):
        return None
    return data


def write_wav(path: str, pcm: torch.Tensor, rate: int) -> None:
    """Mono 16-bit WAV. The file must not exist yet."""
    with open(path, "xb") as fh:
        with wave_file.open(fh, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(rate))
            w.writeframes(pcm.to(torch.int16).numpy().astype("<i2").tobytes())


def read_wav(path: str):
    """A mono or stereo 16-bit WAV -> (float mono tensor, rate); None when it is something else."""
    try:
        with wave_file.open(path, "rb") as w:
            if w.getsampwidth() != 2 or w.getnchannels() not in (1, 2):
                return None
            rate, channels = w.getframerate(), w.getnchannels()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / PCM_SCALE
    except Exception:
        return None
    if channels == 2:
        data = data.reshape(-1, 2).mean(1)
    return torch.from_numpy(np.ascontiguousarray(data)), rate


def clip_pairs(folder: str) -> list[str]:
    """Names (without extension) of the .wav files that have a text next to them, in name order."""
    try:
        names = sorted(os.listdir(folder), key=lambda n: (n.casefold(), n))
    except OSError:
        return []
    out = []
    for n in names:
        stem, ext = os.path.splitext(n)
        if ext.lower() != ".wav" or not os.path.isfile(os.path.join(folder, n)):
            continue
        try:
            with open(os.path.join(folder, stem + ".txt"), "r", encoding="utf-8") as fh:
                if fh.read().strip():
                    out.append(stem)
        except (OSError, ValueError):
            pass
    return out


def inspect_folder(folder: str) -> dict:
    """What is in the output folder: {"exists", "is_dir", "entries" (this node's unfinished work and set-aside clips
    left out), "manifest", "listed" (the clips of the list: a bare .wav name with a bare .txt name; any other entry
    of a list is ignored whole), "edited" (texts whose bytes differ from the list's hash), "edited_audio", "missing",
    "extra" (.wav/.txt the list does not name), "pairs", "held" (folders of old clips an earlier run set aside and
    could not put back or delete: [(name, files)])}."""
    st = {"path": folder, "exists": os.path.exists(folder), "is_dir": os.path.isdir(folder), "entries": [],
          "manifest": None, "listed": [], "edited": [], "edited_audio": [], "missing": [], "extra": [], "pairs": [], "held": []}
    if not st["is_dir"]:
        return st
    names = sorted(os.listdir(folder))
    st["entries"] = [n for n in names if not n.startswith((BUILDING, HOLDING))]
    for n in names:
        if n.startswith(HOLDING) and os.path.isdir(os.path.join(folder, n)):
            try:
                inside = sorted(os.listdir(os.path.join(folder, n)))
            except OSError:
                inside = ["(cannot be read)"]
            if inside:
                st["held"].append((n, inside))
    st["pairs"] = clip_pairs(folder)
    man = read_manifest(folder)
    if man is None:
        return st
    st["manifest"] = man
    for c in man["clips"]:
        wav, txt = c.get("wav"), c.get("txt")
        if not (bare_name(wav) and wav.lower().endswith(".wav") and bare_name(txt) and txt.lower().endswith(".txt")):
            continue                                            # not a clip: never taken, whatever it names
        for name, key, changed in ((wav, "wav_sha1", "edited_audio"), (txt, "text_sha1", "edited")):
            st["listed"].append(name)
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                st["missing"].append(name)
            elif not isinstance(c.get(key), str) or file_sha1(path) != c[key]:     # no hash: cannot be shown untouched
                st[changed].append(name)
    listed = {name_key(n) for n in st["listed"]}
    st["extra"] = [n for n in st["entries"] if n.lower().endswith((".wav", ".txt")) and name_key(n) not in listed]
    return st


def some(names: list[str], n: int = 5) -> str:
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def folder_refusal(st: dict, mode: str) -> str:
    """Why this folder cannot be used in this mode ('' when it can). Nothing is changed by asking."""
    path = st["path"]
    if mode not in MODES:
        return f"BFS Voice Dataset: if_dataset_exists is '{mode}'; it must be one of: {', '.join(MODES)}."
    if st["exists"] and not st["is_dir"]:
        return f"BFS Voice Dataset: '{path}' is a file, not a folder."
    if st["held"]:                                              # before anything else: nothing may be cleaned up next to it
        name, inside = st["held"][0]
        return (f"BFS Voice Dataset: '{os.path.join(path, name)}' holds clips an earlier run was replacing ({some(inside)}). "
                f"Move them back into '{path}' to keep them, or delete that folder to drop them; then queue again. Nothing was changed.")
    if mode == MODE_KEEP:
        if not st["pairs"]:
            return (f"BFS Voice Dataset: nothing to keep in '{path}': no .wav with a .txt next to it. Choose replace to make the clips.")
        return ""
    if not st["entries"]:
        return ""
    if st["manifest"] is None:
        return (f"BFS Voice Dataset: '{path}' holds files this node did not write ({some(st['entries'])}). "
                f"Choose an empty or new folder. Nothing was changed.")
    if st["extra"]:
        return (f"BFS Voice Dataset: '{path}' holds clips this node did not write ({some(st['extra'])}). These would be "
                f"trained on together with the new clips. Move them away, or choose keep to use the folder as it is. Nothing was changed.")
    if mode == MODE_REPLACE and (st["edited"] or st["edited_audio"] or st["missing"]):
        what = [f"{label}: {some(st[key])}" for label, key in (("texts edited", "edited"), ("audio edited", "edited_audio"),
                                                              ("files removed", "missing")) if st[key]]
        return (f"BFS Voice Dataset: the clips in '{path}' were changed by hand ({'; '.join(what)}). Choose keep to use your "
                f"changes, or replace even if edited to discard them. Nothing was changed.")
    return ""


def settings_problem(mode=None, min_seconds=None, max_seconds=None, silence_db=None, keep_unbroken_seconds=None) -> str:
    """What is wrong with the settings ('' when nothing is). None: not known yet (fed by a link), not checked.
    ComfyUI leaves these checks to the node for every input its VALIDATE_INPUTS names."""
    if mode is not None and mode not in MODES:
        return f"BFS Voice Dataset: if_dataset_exists is '{mode}'; it must be one of: {', '.join(MODES)}."
    for name, value in (("min_seconds", min_seconds), ("max_seconds", max_seconds), ("silence_db", silence_db),
                        ("keep_unbroken_seconds", keep_unbroken_seconds)):
        lo, hi = LIMITS[name]
        if value is not None and not (isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi):
            return f"BFS Voice Dataset: {name} is {value!r}; it must be between {lo:g} and {hi:g}."
    if min_seconds is not None and max_seconds is not None and max_seconds < min_seconds + 2:
        return f"BFS Voice Dataset: max_seconds ({max_seconds:g}) must be at least 2 more than min_seconds ({min_seconds:g})."
    if keep_unbroken_seconds is not None and max_seconds is not None and 0 < keep_unbroken_seconds <= max_seconds:
        # on, and yet it could keep nothing: refused, so that it is not read as "nothing was found to keep"
        return (f"BFS Voice Dataset: keep_unbroken_seconds ({keep_unbroken_seconds:g}) must be 0 (off) or more than "
                f"max_seconds ({max_seconds:g}).")
    return ""


def remove_unfinished(folder: str) -> None:
    """Removes this node's unfinished work (.bfs_voice_building_*), and set-aside folders that are EMPTY. A set-aside
    folder with files in it holds somebody's old clips and is never removed here."""
    for n in os.listdir(folder):
        path = os.path.join(folder, n)
        if n.startswith(BUILDING) and os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        elif n.startswith(HOLDING) and os.path.isdir(path) and not os.path.islink(path):
            try:
                os.rmdir(path)
            except OSError:
                pass


def swap_dataset(folder: str, building: str, old_names, new_names) -> str:
    """The new dataset takes the old one's place, by renames only, and reversibly.

    The old files (those of old_names that may be taken and are there) move into a set-aside folder next to the
    building folder; the new files move in from the building folder, in the order given (the list last: with it
    the new dataset is complete), never onto a file that is there. If anything fails, what moved in goes back and
    what moved out is put back, and the error says so. Only then is the set-aside folder deleted.
    Returns a warning when the old clips could not be deleted afterwards ('' otherwise)."""
    holding = os.path.join(folder, HOLDING + os.path.basename(building)[len(BUILDING):])
    take = []
    for n in old_names:
        path = os.path.join(folder, n) if may_take(n) else ""
        if path and os.path.lexists(path) and (os.path.islink(path) or not os.path.isdir(path)) and n not in take:
            take.append(n)
    out, into, at = [], [], ""
    try:
        if take:
            os.mkdir(holding)
        for n in take:
            at = n
            os.replace(os.path.join(folder, n), os.path.join(holding, n))
            out.append(n)
        for n in new_names:
            at = n
            if os.path.lexists(os.path.join(folder, n)):
                raise FileExistsError(f"a file of that name is in the way")
            os.replace(os.path.join(building, n), os.path.join(folder, n))
            into.append(n)
    except BaseException as cause:
        stuck = []
        for n in reversed(into):                                # the new files go back where they came from
            try:
                os.replace(os.path.join(folder, n), os.path.join(building, n))
            except OSError:
                stuck.append(n)
        for n in reversed(out):                                 # the old files are put back, the list last
            try:
                if os.path.lexists(os.path.join(folder, n)):
                    raise FileExistsError(n)
                os.replace(os.path.join(holding, n), os.path.join(folder, n))
            except OSError:
                stuck.append(n)
        try:
            os.rmdir(holding)                                   # only when it is empty
        except OSError:
            pass
        if stuck:
            raise RuntimeError(f"BFS Voice Dataset: the clips in '{folder}' could not be replaced ({at}: {cause}), and {len(stuck)} old "
                               f"files could not be put back ({some(stuck)}). They are in '{holding}'. Move them back into '{folder}', "
                               f"or delete that folder to drop them; then queue again. The new clips were not kept.") from cause
        if isinstance(cause, OSError):
            raise RuntimeError(f"BFS Voice Dataset: the clips in '{folder}' could not be replaced ({at}: {cause}). If a clip is open "
                               f"in another program, close it and queue again. Nothing was changed.") from cause
        raise
    shutil.rmtree(holding, ignore_errors=True)
    if os.path.isdir(holding) and os.listdir(holding):
        return (f"Warning: the old clips could not be deleted and are in '{holding}'. Delete that folder; until then this "
                f"node refuses the output folder.")
    return ""


# ---------------------------------------------------------------- the report and the preview

def spread(n: int, count: int = PREVIEW_CLIPS) -> list[int]:
    """Up to `count` places spread evenly over n items, the first and the last among them."""
    count = min(count, n)
    return [round(i * (n - 1) / max(1, count - 1)) for i in range(count)] if count > 1 else list(range(count))


def preview_of(folder: str, clips: list[dict]):
    """The preview of a dataset, read back from a few of its files (clips at the first clip's rate)."""
    same = [c for c in clips if c.get("sample_rate") == clips[0].get("sample_rate")] if clips else []
    return make_preview([got for got in (read_wav(os.path.join(folder, same[i]["wav"])) for i in spread(len(same))) if got], pick=False)


def make_preview(clips: list[tuple[torch.Tensor, int]], pick: bool = True):
    """Up to PREVIEW_CLIPS clips spread over the list, with a short silence between them -> (mono float, rate).
    Clips at another rate than the first are left out: one preview has one rate."""
    if not clips:
        return torch.zeros(22050), 44100
    rate = clips[0][1]
    same = [c for c, r in clips if r == rate]
    picked = [same[i] for i in spread(len(same))] if pick else same
    gap, parts, length = torch.zeros(int(PREVIEW_GAP_S * rate)), [], 0
    for c in picked:
        if parts and length + len(c) > PREVIEW_MAX_S * rate:
            break
        parts += ([gap] if parts else []) + [c.float()]
        length += len(c) + len(gap)
    return torch.cat(parts)[: int(PREVIEW_MAX_S * rate)], rate


def write_report(folder: str, recs: list[dict], kept: list[dict], language: str, model_label: str, notes: list[str]) -> str:
    lines = [f"{MADE_BY}, {time.strftime('%Y-%m-%d %H:%M')}", f"Folder: {folder}"]
    if kept:
        secs = [c["seconds"] for c in kept]
        lines.append(f"Kept {len(kept)} clips, {spoken(sum(secs))} (shortest {min(secs):.1f} s, longest {max(secs):.1f} s, "
                     f"average {sum(secs) / len(secs):.1f} s). Language: {language}. Model: {model_label or 'none'}.")
        lines.append(f"One pass over these clips = {len(kept)} training steps.")
    else:
        lines.append("Kept 0 clips. Nothing was written.")
    lines += ["", "Per recording:"]
    width = max(len(r["name"]) for r in recs)
    warnings = []
    for k, r in enumerate(recs):
        mine = [c for c in kept if c["recording"] == k]
        reasons = {}
        for d in r["dropped"]:
            reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        why = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])))
        u = sum(1 for c in mine if c.get("unbroken"))
        line = (f"  {r['name']:<{width}}  in {clock(r['seconds'])}  speech found {clock(r['speech'])}  "
                f"kept {clock(sum(c['seconds'] for c in mine))} in {len(mine)} clips" + (f" ({u} kept whole)" if u else "") +
                f"  dropped {len(r['dropped'])}" + (f": {why}" if why else ""))
        if r["pause_db"] is not None:
            line += f"  pauses {r['pause_db']:.0f} dB below the voice"
            if r["pause_db"] < QUIET_PAUSES_DB and r["candidates"]:
                warnings.append(f"  {r['name']}: the pauses are not quiet ({r['pause_db']:.0f} dB below the voice). Background sound is left under the voice; listen to its clips.")
        if r["note"]:
            line += f"  [{r['note']}]"
            warnings.append(f"  {r['name']}: nothing used, {r['note']}.")
        lines.append(line)
    warnings += [f"  {n}" for n in notes]
    if warnings:
        lines += ["", "Warnings:"] + warnings
    whole = [c for c in kept if c.get("unbroken")]
    if whole:
        lines += ["", f"Kept whole, no pause to cut at (first {min(DROPPED_SHOWN, len(whole))} of {len(whole)}):"]
        lines += [f"  {recs[c['recording']]['name']:<{width}}  {c['wav']}  {stamp(c['start'])}-{stamp(c['end'])}  ({c['seconds']:.1f} s)"
                  for c in whole[:DROPPED_SHOWN]]
    dropped = [(r["name"], d) for r in recs for d in r["dropped"]]
    if dropped:
        lines += ["", f"Dropped (first {min(DROPPED_SHOWN, len(dropped))} of {len(dropped)}):"]
        lines += [f"  {name:<{width}}  {stamp(d['start'])}-{stamp(d['end'])}  {d['reason']} ({d['end'] - d['start']:.1f} s)"
                  + (", tried whole: no pause to cut at" if d.get("unbroken") else "")
                  + (f", quietest moment {int(math.floor(d['quietest_db'] + 1e-6))} dB below the voice" if "quietest_db" in d else "")
                  for name, d in dropped[:DROPPED_SHOWN]]
        if any(d["reason"] == "no pause to cut at" for _, d in dropped):
            lines += ["", '"no pause to cut at": speech with no pause of 0.12 s in it. To find pauses in it, set silence_db to its '
                          "quietest moment or lower (not under 20). To keep it whole, set keep_unbroken_seconds to a little more than "
                          "its length (at most 30). Then make the clips again."]
    if kept:
        lines += ["", "Check before training: play the preview and read a few .txt files next to their .wav. Delete the .wav and .txt "
                      "of a clip with music, another voice or a wrong text; small text mistakes can be fixed in the .txt. Then set "
                      "if_dataset_exists to keep."]
        if whole:
            lines.append("Clips kept whole are long: read each one's .txt against its .wav from the first word to the last. Before a "
                         "long training run a short one (as many steps as there are clips, at least 100): it meets every clip once, so "
                         "a clip too long for the GPU's memory shows there.")
    return "\n".join(lines)


def keep_dataset(folder: str, st: dict) -> dict:
    """The folder as it is: nothing is cut, heard or written."""
    clips, loaded = [], []
    for stem in st["pairs"]:
        got = read_wav(os.path.join(folder, stem + ".wav"))
        seconds = len(got[0]) / got[1] if got else 0.0
        clips.append({"wav": stem + ".wav", "txt": stem + ".txt", "seconds": seconds, "sample_rate": got[1] if got else None})
        if got:
            loaded.append(got)
    total = sum(c["seconds"] for c in clips)
    report = f"{MADE_BY}: kept as it is: {len(clips)} clips, {clock(total)}, in {folder}."
    if st["manifest"] is not None:
        removed = len({name_key(os.path.splitext(n)[0]) for n in st["missing"]})
        report += (f" {len(st['edited'])} texts edited, {len(st['edited_audio'])} clips with edited audio, {removed} clips removed "
                   f"since this node wrote them.")
        if st["extra"]:
            report += f" {len(st['extra'])} files this node did not write are in the folder too ({some(st['extra'])})."
    report += f"\nOne pass over these clips = {len(clips)} training steps."
    return {"folder": folder, "report": report, "clips": clips, "preview": make_preview(loaded)}


def build_dataset(items, out_dir, *, mode, language, min_seconds, max_seconds, silence_db, transcribe,
                  model_label="", progress=None, check_interrupt=None, keep_unbroken_seconds=0.0) -> dict:
    """Recordings -> a folder of clips with their texts.

    items: [(name, waveform [channels, samples] float, sample rate)]. transcribe(wave [samples] float mono, sample
    rate) -> (text, confidence or None); it is given the very samples that are written to the file.
    keep_unbroken_seconds: speech with no pause to cut at is kept whole up to this length (0: off), see cut_recording.
    Returns {"folder", "report", "clips" (the manifest entries), "preview": (mono float, rate)}."""
    problem = settings_problem(mode, min_seconds, max_seconds, silence_db, keep_unbroken_seconds)     # a linked value is only known now
    if problem:
        raise ValueError(problem)
    folder = os.path.abspath(out_dir)
    st = inspect_folder(folder)
    refusal = folder_refusal(st, mode)
    if refusal:
        raise ValueError(refusal)
    if mode == MODE_KEEP:
        return keep_dataset(folder, st)
    if not items:
        raise ValueError("BFS Voice Dataset: no audio is connected. Connect the vocals of a separation node, or BFS Voice Files; "
                         "or choose keep to use the clips already in the folder.")

    recs = []
    for (name, wave, rate), prefix in zip(items, unique_prefixes([n for n, _, _ in items])):
        if check_interrupt:
            check_interrupt()
        rec = cut_recording(wave, int(rate), min_seconds=min_seconds, max_seconds=max_seconds, silence_db=silence_db,
                            keep_unbroken_seconds=keep_unbroken_seconds)
        rec.update(name=str(name), prefix=prefix, rate=int(rate))
        print(f"[BFSNodes] Voice Dataset: {name}: {clock(rec['seconds'])} in, speech {clock(rec['speech'])}, "
              f"{len(rec['candidates'])} clips to check" + (f" ({rec['note']})" if rec["note"] else ""))
        recs.append(rec)

    os.makedirs(folder, exist_ok=True)
    remove_unfinished(folder)
    building = os.path.join(folder, BUILDING + uuid.uuid4().hex[:8])
    os.mkdir(building)
    bar = progress(sum(len(r["candidates"]) for r in recs)) if progress else _NoBar()
    kept, notes = [], []
    try:
        for index, rec in enumerate(recs):
            count = 0
            for cand in rec["candidates"]:
                if check_interrupt:
                    check_interrupt()
                rate, seconds = rec["rate"], (cand["end"] - cand["start"]) / rec["rate"]
                mark = {k: cand[k] for k in ("unbroken", "quietest_db") if k in cand}     # a clip kept whole stays marked
                drop = lambda reason: rec["dropped"].append({"start": cand["start"] / rate, "end": cand["end"] / rate, "reason": reason, **mark})
                pcm = level_clip(cand["audio"], cand["rms_db"], rate)
                if pcm is None:
                    drop("too quiet")
                    bar.update(1)
                    continue
                text, confidence = transcribe(pcm.float() / PCM_SCALE, rate)
                text = " ".join(str(text or "").split())
                if confidence is not None and not math.isfinite(confidence):
                    confidence = None
                    unmeasured = "confidence was not measured for some clips: the model's answer was not a number"
                    notes += [] if unmeasured in notes else [unmeasured]
                problem = text_problem(text, seconds, confidence)
                if problem:
                    drop(problem)
                    bar.update(1)
                    continue
                count += 1
                stem = f"{rec['prefix']}_{count:04d}"
                write_wav(os.path.join(building, stem + ".wav"), pcm, rate)
                with open(os.path.join(building, stem + ".txt"), "x", encoding="utf-8", newline="\n") as fh:
                    fh.write(text + "\n")
                kept.append({"wav": stem + ".wav", "txt": stem + ".txt", "source": rec["name"], "recording": index,
                             "start": round(cand["start"] / rate, 3), "end": round(cand["end"] / rate, 3),
                             "seconds": round(len(pcm) / rate, 3), "sample_rate": rate,
                             "wav_sha1": file_sha1(os.path.join(building, stem + ".wav")),
                             "text_sha1": file_sha1(os.path.join(building, stem + ".txt")),
                             "confidence": None if confidence is None else round(float(confidence), 4)})
                if cand.get("unbroken"):
                    kept[-1]["unbroken"] = True
                bar.update(1)
        note = getattr(transcribe, "note", "")
        if note:
            notes.append(note)
        for rec in recs:
            rec["dropped"].sort(key=lambda d: d["start"])       # in the order of the recording, whatever dropped them
        report = write_report(folder, recs, kept, language, model_label, notes)
        if not kept:
            raise ValueError("BFS Voice Dataset: no clip could be made. Clips already in the folder were left as they are.\n\n" + report)
        manifest = {"made_by": MADE_BY, "format": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "settings": {"language": language, "model": model_label, "min_seconds": min_seconds,
                                 "max_seconds": max_seconds, "silence_db": silence_db,
                                 "keep_unbroken_seconds": keep_unbroken_seconds},
                    "clips": kept,
                    "dropped": [dict(d, source=r["name"]) for r in recs for d in r["dropped"]],
                    "recordings": [{"name": r["name"], "seconds": round(r["seconds"], 3), "speech": round(r["speech"], 3),
                                    "formed": r["formed"], "discarded": r["discarded"],
                                    "kept": sum(1 for c in kept if c["recording"] == k),
                                    "unbroken": sum(1 for c in kept if c["recording"] == k and c.get("unbroken")),
                                    "dropped": len(r["dropped"]), "pause_db": r["pause_db"], "note": r["note"]}
                                   for k, r in enumerate(recs)]}
        with open(os.path.join(building, MANIFEST), "w", encoding="utf-8") as fh:     # written here: the swap only renames
            json.dump(manifest, fh, indent=1, ensure_ascii=False)
        with open(os.path.join(building, REPORT), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(report + "\n")
        now = inspect_folder(folder)                            # the run took minutes: the folder as it is at this moment
        refusal = folder_refusal(now, mode)
        if refusal:
            raise ValueError(refusal)
        warning = swap_dataset(folder, building, [MANIFEST, REPORT] + now["listed"],
                               [n for c in kept for n in (c["wav"], c["txt"])] + [REPORT, MANIFEST])
        if warning:
            print(f"[BFSNodes] Voice Dataset: {warning}")
            report += "\n\n" + warning
    finally:
        shutil.rmtree(building, ignore_errors=True)
    return {"folder": folder, "report": report, "clips": kept, "preview": preview_of(folder, kept), "recordings": manifest["recordings"]}


# ---------------------------------------------------------------- Whisper

def has_model(path: str) -> bool:
    """A folder with a model in it: its config.json and its weights (not only what a cut-off download left)."""
    try:
        names = os.listdir(path)
    except OSError:
        return False
    return "config.json" in names and any(n.endswith((".safetensors", ".bin")) and n.startswith(("model", "pytorch_model")) for n in names)


def resolve_whisper_dir(model_ref: str, models_dir: str, download=None) -> str:
    """A folder with a model in it is used as it is (a full path, or a name inside <models>/whisper). Anything else is
    a Hugging Face name, fetched into <models>/whisper/<last part of the name>; a download that was cut off is taken
    up again."""
    ref = str(model_ref or "").strip().strip("\"'").strip()
    if not ref:
        raise ValueError("BFS Voice Dataset: whisper_model is empty.")
    home = os.path.join(models_dir, "whisper")
    for path in (os.path.expanduser(ref), os.path.join(home, ref)):
        if has_model(path):
            return path
    if os.path.isabs(os.path.expanduser(ref)):
        raise ValueError(f"BFS Voice Dataset: whisper_model '{ref}' is a path, but there is no model in it (a config.json and a "
                         f"model.safetensors are expected). Give a Hugging Face name such as openai/whisper-large-v3-turbo instead.")
    target = os.path.join(home, ref.replace("\\", "/").rstrip("/").split("/")[-1])
    if not has_model(target):
        if download is None:
            from huggingface_hub import snapshot_download as download
        print(f"[BFSNodes] Voice Dataset: fetching {ref} into {target}")
        download(repo_id=ref, local_dir=target, allow_patterns=["*.json", "*.txt", "model.safetensors"])
        if not has_model(target):
            raise ValueError(f"BFS Voice Dataset: '{ref}' was fetched into '{target}', but there is no model.safetensors in it. "
                             f"Use a Whisper model that has one (for example openai/whisper-large-v3-turbo).")
    return target


def token_confidence(model, input_features, ids, eos_id: int, prefix_ids) -> float | None:
    """Mean log-probability the model gives the text it wrote, from one more forward pass. Text tokens are the ids
    below eos_id (every Whisper special token is at or above it). None when there is no text."""
    ids = [int(t) for t in ids]
    text = [t for t in ids if t < eos_id]
    lead = []
    for t in ids:
        if t < eos_id:
            break
        lead.append(t)
    prefix = lead or [int(t) for t in (prefix_ids or [])]
    if not text or not prefix:
        return None
    seq = torch.tensor([prefix + text], device=input_features.device)
    logp = torch.log_softmax(model(input_features=input_features, decoder_input_ids=seq).logits[0].float(), dim=-1)
    at = torch.arange(len(prefix) - 1, len(prefix) - 1 + len(text), device=logp.device)
    return float(logp[at, torch.tensor(text, device=logp.device)].mean())


def load_whisper(model_dir: str):
    """(processor, model) from a folder. No dtype argument: its name differs between transformers 4 and 5."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    return WhisperProcessor.from_pretrained(model_dir), WhisperForConditionalGeneration.from_pretrained(model_dir)


def heard_language(model, features) -> str:
    """The language Whisper hears in a clip, as its code ('en'): the language token it finds most likely as the
    first thing to write. One short forward pass; the same choice generate() makes when it is given no language."""
    config = model.generation_config
    codes = {int(i): str(t).strip("<|>") for t, i in config.lang_to_id.items()}
    start = torch.tensor([[int(config.decoder_start_token_id)]], device=features.device)
    logits = model(input_features=features, decoder_input_ids=start).logits[0, -1].float()
    ids = sorted(codes)
    return codes[ids[int(logits[ids].argmax())]]


class WhisperTranscriber:
    """Whisper through transformers: transcribe(wave, rate) -> (text, confidence). Only calls that are the same in
    transformers 4.5x and 5.x are used (no pipeline, no dtype argument, no max_new_tokens). With language "auto" the
    language is heard per clip first and then given to Whisper, so the text and its confidence rest on the same one."""

    def __init__(self, model_dir: str, language: str, device=None, load=load_whisper):
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.processor, model = load(model_dir)
        self.model = model.eval().to(self.device)
        if self.device.type == "cuda":
            self.model = self.model.half()
        self.dtype = next(self.model.parameters()).dtype
        lang = str(language or "").strip().lower()
        self.many = bool(getattr(self.model.generation_config, "is_multilingual", True))
        self.language = None if lang in ("", "auto") else lang       # None: heard per clip
        self.eos = int(self.model.config.eos_token_id)
        self.prefixes, self.languages, self.notes = {}, {}, []

    @property
    def note(self) -> str:
        notes = list(self.notes)
        if len(self.languages) > 1:
            heard = ", ".join(f"{k} in {v} clips" for k, v in sorted(self.languages.items(), key=lambda kv: (-kv[1], kv[0])))
            notes.append(f"Whisper heard more than one language ({heard}); set language if that is wrong")
        return "; ".join(notes)

    def say(self, note: str) -> None:
        if note not in self.notes:
            self.notes.append(note)

    def prefix(self, language):
        """The tokens Whisper's answer starts with for this language (the text's confidence is measured after them)."""
        if language not in self.prefixes:
            try:
                tok = self.processor.tokenizer
                if self.many:
                    tok.set_prefix_tokens(language=language, task="transcribe", predict_timestamps=False)
                self.prefixes[language] = [int(t) for t in tok.prefix_tokens]
            except Exception as e:
                self.prefixes[language] = []
                self.say(f"confidence was not measured: {e!r}")
        return self.prefixes[language]

    def __call__(self, wave: torch.Tensor, rate: int):
        import torchaudio.functional as TAF
        x = wave.float().cpu()
        if int(rate) != 16000:
            x = TAF.resample(x, int(rate), 16000)
        feats = self.processor(x.numpy(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        features = feats.input_features.to(self.device, self.dtype)
        with torch.no_grad():
            language, measure = self.language, True
            if self.many and language is None:
                try:
                    language = heard_language(self.model, features)
                    self.languages[language] = self.languages.get(language, 0) + 1
                except Exception as e:                      # Whisper then guesses itself; its choice is not known here
                    measure = False
                    self.say(f"confidence was not measured with language auto: {e!r}")
            options = {} if not self.many else ({"task": "transcribe"} if language is None else {"task": "transcribe", "language": language})
            ids = self.model.generate(features, attention_mask=feats.attention_mask.to(self.device), **options)
            text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
            confidence = None
            if measure:
                try:
                    confidence = token_confidence(self.model, features, ids[0].tolist(), self.eos, self.prefix(language))
                    if confidence is None and any(c.isalnum() for c in text):
                        self.say("confidence was not measured: the start of Whisper's answer is not known")
                except Exception as e:
                    self.say(f"confidence was not measured: {e!r}")
        return text, confidence

    def close(self) -> None:
        try:
            self.model.to("cpu")
        except Exception:
            pass
        self.model = self.processor = None


def _torch_device():
    try:
        import comfy.model_management as mm
    except Exception:
        return torch.device("cpu")
    device = mm.get_torch_device()
    try:
        mm.free_memory(4 * 1024 ** 3, device)
    except Exception:
        pass
    return device


def _make_transcriber(whisper_model: str, language: str):
    model_dir = resolve_whisper_dir(whisper_model, _comfy_dirs()[2])
    return WhisperTranscriber(model_dir, language, _torch_device())


class LazyTranscriber:
    """Loads the model at the first clip that needs it, and lets it go when closed."""

    def __init__(self, make):
        self.make, self.engine, self.note = make, None, ""

    def __call__(self, wave, rate):
        if self.engine is None:
            self.engine = self.make()
        out = self.engine(wave, rate)
        self.note = getattr(self.engine, "note", "") or self.note
        return out      # (the note is read after the last clip: what the engine has to say about the whole run)

    def close(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                engine.close()
            finally:
                try:
                    import comfy.model_management as mm
                    mm.soft_empty_cache()
                except Exception:
                    pass


# ---------------------------------------------------------------- the dataset node

class BFSVoiceDataset:
    """Voice tracks -> clips with their texts in one folder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "output_folder": ("STRING", {"default": "voice_dataset/my_voice", "tooltip": "Where the clips go: NAME_0001.wav with NAME_0001.txt (what is said in it). A plain name is created inside ComfyUI's output folder; a full path is used as it is. Use a folder of its own: this node refuses a folder that holds files but no list of its own clips, and clips it did not write."}),
                "if_dataset_exists": (list(MODES), {"default": MODE_REPLACE, "tooltip": "What to do when the folder already holds clips from this node. replace: remove them and write new ones, but stop if you changed them by hand (edited a text or a clip's audio, deleted a clip). keep: use the folder as it is and do no work; choose this after you checked and corrected the clips. replace even if edited: remove them whatever you changed."}),
                "language": ("STRING", {"default": "en", "tooltip": "Language spoken, as a Whisper code (en, de, fr, ja ...). auto: the language is heard for each clip first; name it when you know it."}),
                "whisper_model": ("STRING", {"default": "openai/whisper-large-v3-turbo", "tooltip": "The model that writes down what is said. A Hugging Face name is downloaded once into ComfyUI/models/whisper; a folder path is used as it is."}),
                "min_seconds": ("FLOAT", {"default": 3.0, "min": LIMITS["min_seconds"][0], "max": LIMITS["min_seconds"][1], "step": 0.5, "tooltip": "Shortest clip to keep."}),
                "max_seconds": ("FLOAT", {"default": 12.0, "min": LIMITS["max_seconds"][0], "max": LIMITS["max_seconds"][1], "step": 0.5, "tooltip": "Longest clip. Longer speech is cut at a pause. Lower this if training runs out of GPU memory."}),
                "silence_db": ("FLOAT", {"default": 35.0, "min": LIMITS["silence_db"][0], "max": LIMITS["silence_db"][1], "step": 1.0, "tooltip": "How much quieter than your voice a moment must be to count as a pause. Raise it if clips are cut inside words, lower it if background sound keeps pauses from being found."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The voice to cut, one item per recording: the vocals of a separation node, or BFS Voice Files directly for clean recordings. Not needed with keep."}),
                "names": ("STRING", {"forceInput": True, "tooltip": "BFS Voice Files' name output, so clips are named after their recording."}),
                "keep_unbroken_seconds": ("FLOAT", {"default": 0.0, "min": LIMITS["keep_unbroken_seconds"][0], "max": LIMITS["keep_unbroken_seconds"][1], "step": 0.5, "tooltip": "0: off. Speech with no pause to cut at is dropped (the report says 'no pause to cut at'). Set a length here, more than max_seconds and at most 30, to keep such speech whole as one long clip when it is no longer than this many seconds. Longer speech is still dropped. The report lists the clips kept whole: read their texts against the sound. Long clips need more GPU memory in training. Used when the clips are made, not with keep."}),
            },
        }

    INPUT_IS_LIST = True
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING", "AUDIO", "INT")
    RETURN_NAMES = ("dataset_folder", "report", "preview", "clips")
    OUTPUT_TOOLTIPS = ("The folder with the clips. Connect to VoxCPM Dataset Maker's audio_directory.",
                       "What was kept and dropped, per recording, and why.",
                       "A few of the kept clips one after another, to listen to.",
                       "Number of clips: one pass over them in training is this many steps.")
    FUNCTION = "build"
    CATEGORY = "BFS/voice"
    DESCRIPTION = "Cuts voice recordings at pauses into short clips, evens out their level, writes down what is said in each with Whisper, and saves NAME_0001.wav + NAME_0001.txt in one folder: the layout voice training (VoxCPM Dataset Maker) reads."

    @staticmethod
    def _folder(output_folder) -> str:
        return resolve_folder(one(output_folder), _comfy_dirs()[1])

    @classmethod
    def VALIDATE_INPUTS(cls, output_folder=None, if_dataset_exists=None, min_seconds=None, max_seconds=None, keep_unbroken_seconds=None):
        # Named inputs only, no **kwargs: ComfyUI skips its own range and choice checks for every input named here
        # (and for all of them with **kwargs), so settings_problem makes them. A linked input arrives as (None,).
        mode = one(if_dataset_exists)
        problem = settings_problem(mode, one(min_seconds), one(max_seconds), keep_unbroken_seconds=one(keep_unbroken_seconds))
        if problem:
            return problem
        if one(output_folder) is None or mode is None:          # fed by a link: checked when it runs
            return True
        path = cls._folder(output_folder)
        if not path:
            return "BFS Voice Dataset: output_folder is empty."
        return folder_refusal(inspect_folder(path), mode) or True

    @classmethod
    def IS_CHANGED(cls, output_folder=None, if_dataset_exists=None, **_):
        mode = one(if_dataset_exists)
        if mode is None:                        # not known before the run: always run
            return float("nan")                 # (a new one each time: ComfyUI compares the object)
        if mode != MODE_KEEP:
            return ""
        if one(output_folder) is None:          # keep exists so that hand edits are seen: a folder that cannot be watched
            return float("nan")
        path = cls._folder(output_folder)
        names = [n for n in sorted(os.listdir(path)) if n.lower().endswith((".wav", ".txt"))] if path and os.path.isdir(path) else []
        return folder_stamp(path, names)

    def build(self, output_folder, if_dataset_exists, language, whisper_model, min_seconds, max_seconds, silence_db,
              audio=None, names=None, keep_unbroken_seconds=None):
        mode, language, whisper_model = one(if_dataset_exists), str(one(language) or "").strip() or "en", str(one(whisper_model) or "").strip()
        path = self._folder(output_folder)
        if not path:
            raise ValueError("BFS Voice Dataset: output_folder is empty.")
        audios = [a for a in (audio if isinstance(audio, list) else [audio]) if a is not None] if audio is not None else []
        labels = [str(n) for n in (names if isinstance(names, list) else [names])] if names is not None else None
        if labels is not None and audios and len(labels) != len(audios):
            raise ValueError(f"BFS Voice Dataset: {len(labels)} names for {len(audios)} recordings; connect both from the same BFS Voice Files.")
        items = []
        for i, a in enumerate(audios):
            base = labels[i] if labels is not None else f"audio_{i + 1:02d}"
            wave = a["waveform"]
            wave = wave[None] if wave.dim() == 2 else wave
            for b in range(wave.shape[0]):
                items.append((base if b == 0 else f"{os.path.splitext(base)[0]}_{b + 1}", wave[b], int(a["sample_rate"])))
        keep = one(keep_unbroken_seconds)                       # not in a prompt saved before 1.130.0: off
        engine = LazyTranscriber(lambda: _make_transcriber(whisper_model, language))
        try:
            out = build_dataset(items, path, mode=mode, language=language, min_seconds=float(one(min_seconds)),
                                max_seconds=float(one(max_seconds)), silence_db=float(one(silence_db)), transcribe=engine,
                                model_label=whisper_model, progress=_progress, check_interrupt=_check_interrupt,
                                keep_unbroken_seconds=0.0 if keep is None else float(keep))
        finally:
            engine.close()
        wave, rate = out["preview"]
        print(f"[BFSNodes] Voice Dataset: {len(out['clips'])} clips in {out['folder']}")
        return {"ui": {"text": [out["report"]]},
                "result": (out["folder"], out["report"], {"waveform": wave.reshape(1, 1, -1), "sample_rate": int(rate)}, len(out["clips"]))}


NODE_CLASS_MAPPINGS = {"BFSVoiceFiles": BFSVoiceFiles, "BFSVoiceDataset": BFSVoiceDataset}
NODE_DISPLAY_NAME_MAPPINGS = {"BFSVoiceFiles": "BFS Voice Files", "BFSVoiceDataset": "BFS Voice Dataset"}
