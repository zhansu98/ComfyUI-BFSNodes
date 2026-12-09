from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name="bfs_voice_dataset"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bfs_voice_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = load_module()
SR = 16000


def speech(seconds, freq=220.0, sr=SR, level=0.3):
    """A tone with a slow tremolo: sound without a pause in it."""
    t = torch.arange(int(round(seconds * sr)), dtype=torch.float64) / sr
    return (level * (0.75 + 0.25 * torch.sin(2 * math.pi * 5 * t)) * torch.sin(2 * math.pi * freq * t)).float()


def silence(seconds, sr=SR):
    return torch.zeros(int(round(seconds * sr)))


def cat(*parts):
    return torch.cat(parts)


def write_wav(path, wave_, sr, channels=1):
    """wave_: [samples] or [channels, samples] float -> 16-bit WAV."""
    x = wave_ if wave_.dim() == 2 else wave_[None].repeat(channels, 1)
    data = (x.clamp(-1, 1) * 32767).round().short().t().contiguous().numpy().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return data, w.getframerate(), w.getnchannels(), w.getsampwidth()


def tone_of(samples, sr):
    x = np.asarray(samples, dtype=np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return int(round(np.fft.rfftfreq(len(x), 1 / sr)[int(spec.argmax())] / 10.0) * 10)


def pcm_sha1(wave_):
    return hashlib.sha1((wave_.double() * 32767).round().short().numpy().astype("<i2").tobytes()).hexdigest()


def sha1_of(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def edges(samples, sr, level=0.01):
    """Seconds of near-silence before the first and after the last sound."""
    on = np.flatnonzero(np.abs(samples.astype(np.float64) / 32767) > level)
    return on[0] / sr, (len(samples) - 1 - on[-1]) / sr


class FakeEar:
    """Stands in for Whisper: says which tone it hears, and remembers exactly what it was given."""

    def __init__(self, answers=None):
        self.heard, self.answers, self.note = [], list(answers or []), ""

    def __call__(self, wave_, sr):
        self.heard.append(pcm_sha1(wave_))
        if self.answers:
            a = self.answers.pop(0)
            if isinstance(a, Exception):
                raise a
            if a is not None:
                return a
        return f"this clip holds a tone of {tone_of(wave_.numpy(), sr)} hertz", None

    def close(self):
        pass


class LongEar(FakeEar):
    """As FakeEar, with a text long enough for a clip of any length (FakeEar's sentence is too short past 22 s)."""

    def __call__(self, wave_, sr):
        self.heard.append(pcm_sha1(wave_))
        return " ".join(["word"] * max(8, int(len(wave_) / sr * 2))), None


def steady(seconds, freq=200.0, sr=SR, level=0.3):
    """A plain tone, no tremolo: at 200 Hz every 20 ms frame holds whole periods, so its level is the same everywhere."""
    t = torch.arange(int(round(seconds * sr)), dtype=torch.float64) / sr
    return (level * torch.sin(2 * math.pi * freq * t)).float()


HINT = ('"no pause to cut at": speech with no pause of 0.12 s in it. To find pauses in it, set silence_db to its quietest moment or '
        'lower (not under 20). To keep it whole, set keep_unbroken_seconds to a little more than its length (at most 30). Then make '
        'the clips again.')
LONG_CLIPS = ("Clips kept whole are long: read each one's .txt against its .wav from the first word to the last. Before a long "
              "training run a short one (as many steps as there are clips, at least 100): it meets every clip once, so a clip too "
              "long for the GPU's memory shows there.")


def three_tones(sr=SR):
    return cat(silence(0.5, sr), speech(4, 220, sr), silence(1.5, sr), speech(5, 330, sr), silence(1.5, sr), speech(4, 440, sr), silence(0.5, sr))


def unbroken_between(sr=SR):
    """Recording R: a 25 s stretch with no pause between two clips, then a 27 s one."""
    return cat(silence(0.5, sr), speech(5, sr=sr), silence(0.15, sr), speech(25, 330, sr), silence(0.15, sr), speech(6, 440, sr),
               silence(1.5, sr), speech(27, 550, sr), silence(0.5, sr))


def build(items, out, ear=None, mode="replace", **kw):
    args = dict(mode=mode, language="en", min_seconds=3.0, max_seconds=12.0, silence_db=35.0, transcribe=ear or FakeEar())
    args.update(kw)
    return V.build_dataset(items, str(out), **args)


def cut(wave_, sr=SR, **kw):
    args = dict(min_seconds=3.0, max_seconds=12.0, silence_db=35.0)
    args.update(kw)
    return V.cut_recording(wave_[None] if wave_.dim() == 1 else wave_, sr, **args)


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bfs_voice_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "input").mkdir()
        (self.tmp / "output").mkdir()
        (self.tmp / "models").mkdir()
        # ComfyUI is reached only through the first three; other test modules leave partial stand-ins of it in sys.modules
        self.bars, self.interrupt_checks = [], []
        self.real_now = V._now
        for name, fake in (("_comfy_dirs", lambda: (str(self.tmp / "input"), str(self.tmp / "output"), str(self.tmp / "models"))),
                           ("_progress", self._bar), ("_check_interrupt", lambda: self.interrupt_checks.append(1)),
                           ("_now", lambda: time.time() + 3600.0)):      # the tests read files they wrote a moment ago
            p = patch.object(V, name, fake)
            p.start()
            self.addCleanup(p.stop)

    def _bar(self, total):
        bar = type("Bar", (), {"total": total, "done": 0, "update": lambda s, n: setattr(s, "done", s.done + n)})()
        self.bars.append(bar)
        return bar

    def recordings(self, name="voice_in"):
        d = self.tmp / "input" / name
        d.mkdir(parents=True, exist_ok=True)
        return d


class VoiceFilesTest(TempCase):
    def test_lists_media_files_in_name_order_and_ignores_the_rest(self):
        d = self.recordings()
        for n in ("b.WAV", "a.wav", "C.wav"):
            write_wav(d / n, speech(0.5), SR)
        (d / "notes.txt").write_text("not a recording")
        (d / "sub").mkdir()
        write_wav(d / "sub" / "inner.wav", speech(0.5), SR)
        (d / "folder.wav").mkdir()                                        # a folder is not a recording, whatever its name
        self.assertEqual(V.list_media(str(d)), ["a.wav", "b.WAV", "C.wav"])
        audio, names = V.BFSVoiceFiles().load("voice_in")
        self.assertEqual(names, ["a.wav", "b.WAV", "C.wav"])
        self.assertEqual(len(audio), 3)

    def test_every_file_once_and_in_order(self):
        d = self.recordings()
        made = {"one.wav": (220, 1.0), "three.wav": (440, 3.0), "two.wav": (330, 2.0)}
        for n, (f, s) in made.items():
            write_wav(d / n, speech(s, f), SR)
        audio, names = V.BFSVoiceFiles().load("voice_in")
        self.assertEqual(names, ["one.wav", "three.wav", "two.wav"])
        for a, n in zip(audio, names):
            f, s = made[n]
            self.assertEqual(tuple(a["waveform"].shape[:2]), (1, 1))
            self.assertEqual(a["waveform"].shape[2], int(s * SR))
            self.assertEqual(tone_of(a["waveform"][0, 0].numpy(), SR), f)

    def test_keeps_the_files_rate_and_channels(self):
        d = self.recordings()
        write_wav(d / "a.wav", speech(1, sr=22050), 22050)
        write_wav(d / "b.wav", torch.stack([speech(1, 220, 48000), speech(1, 440, 48000)]), 48000)
        audio, _ = V.BFSVoiceFiles().load("voice_in")
        self.assertEqual((audio[0]["sample_rate"], tuple(audio[0]["waveform"].shape)), (22050, (1, 1, 22050)))
        self.assertEqual((audio[1]["sample_rate"], tuple(audio[1]["waveform"].shape)), (48000, (1, 2, 48000)))
        self.assertEqual(tone_of(audio[1]["waveform"][0, 1].numpy(), 48000), 440)
        self.assertEqual(audio[0]["waveform"].dtype, torch.float32)

    def test_more_than_two_channels_become_one(self):
        d = self.recordings()
        write_wav(d / "quad.wav", torch.stack([speech(1, 220)] * 4), SR)
        audio, _ = V.BFSVoiceFiles().load("voice_in")
        self.assertEqual(tuple(audio[0]["waveform"].shape), (1, 1, SR))
        self.assertEqual(tone_of(audio[0]["waveform"][0, 0].numpy(), SR), 220)

    def test_reads_the_sound_of_a_video_container(self):
        import av
        d = self.recordings()
        path = d / "clip.mp4"
        try:
            with av.open(str(path), "w") as out:
                stream = out.add_stream("aac", rate=44100)
                x = speech(1.0, 440, 44100).numpy().astype(np.float32)
                for i in range(0, len(x), 1024):
                    part = x[i:i + 1024]
                    if len(part) < 1024:
                        break
                    frame = av.AudioFrame.from_ndarray(part[None], format="fltp", layout="mono")
                    frame.sample_rate = 44100
                    frame.pts = i
                    out.mux(stream.encode(frame))
                out.mux(stream.encode(None))
        except Exception as e:      # no AAC encoder in this PyAV build
            self.skipTest(f"cannot write an mp4 here: {e!r}")
        audio, names = V.BFSVoiceFiles().load("voice_in")
        self.assertEqual(names, ["clip.mp4"])
        self.assertEqual(audio[0]["sample_rate"], 44100)
        self.assertGreater(audio[0]["waveform"].shape[2], 30000)
        self.assertEqual(tone_of(audio[0]["waveform"][0, 0, 8000:30000].numpy(), 44100), 440)

    def test_unreadable_file_stops_with_its_name(self):
        d = self.recordings()
        write_wav(d / "a.wav", speech(0.5), SR)
        (d / "x.mp3").write_bytes(b"this is not sound at all" * 40)
        with self.assertRaises(ValueError) as cm:
            V.BFSVoiceFiles().load("voice_in")
        self.assertIn("x.mp3", str(cm.exception))
        self.assertIn("cannot be read", str(cm.exception))

    def test_missing_or_empty_folder_is_refused_before_the_run(self):
        self.assertIn("does not exist", V.BFSVoiceFiles.VALIDATE_INPUTS(folder="nowhere"))
        d = self.recordings("empty")
        (d / "readme.txt").write_text("x")
        self.assertIn("no recording", V.BFSVoiceFiles.VALIDATE_INPUTS(folder="empty"))
        write_wav(d / "a.wav", speech(0.5), SR)
        self.assertIs(V.BFSVoiceFiles.VALIDATE_INPUTS(folder="empty"), True)
        self.assertIs(V.BFSVoiceFiles.VALIDATE_INPUTS(), True)          # a linked input is not there to check
        with self.assertRaises(ValueError):
            V.BFSVoiceFiles().load("nowhere")

    def test_a_file_recorded_too_loud_is_named_in_the_console(self):
        import contextlib
        d = self.recordings()
        write_wav(d / "fine.wav", speech(2), SR)
        write_wav(d / "loud.wav", (speech(2, level=1.0) * 4).clamp(-1, 1), SR)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            V.BFSVoiceFiles().load("voice_in")
        lines = [line for line in out.getvalue().splitlines() if "recorded too loud" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("'loud.wav'", lines[0])

    def test_the_limit_also_holds_when_a_header_does_not_say_the_length(self):
        d = self.recordings()
        write_wav(d / "a.wav", speech(40), SR)
        write_wav(d / "b.wav", speech(40), SR)
        with patch.object(V, "media_seconds", lambda path: 0.0):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in", 1)
            self.assertIn("reached at 'b.wav'", str(cm.exception))
            self.assertEqual(len(V.BFSVoiceFiles().load("voice_in", 2)[0]), 2)

    def test_total_minutes_limit_stops_before_decoding(self):
        d = self.recordings()
        write_wav(d / "a.wav", speech(40), SR)
        write_wav(d / "b.wav", speech(40), SR)
        with patch.object(V, "read_audio", side_effect=AssertionError("decoded")):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in", 1)
        self.assertIn("max_total_minutes (1)", str(cm.exception))
        self.assertIn("1:20", str(cm.exception))
        self.assertEqual(len(V.BFSVoiceFiles().load("voice_in", 2)[0]), 2)

    def test_is_changed_follows_names_sizes_and_times(self):
        d = self.recordings()
        write_wav(d / "a.wav", speech(0.5), SR)
        first = V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=120)
        self.assertEqual(first, V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=120))
        self.assertNotEqual(first, V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=60))
        (d / "note.txt").write_text("x")                                   # not a recording: no change
        self.assertEqual(first, V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=120))
        write_wav(d / "b.wav", speech(0.5), SR)
        second = V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=120)
        self.assertNotEqual(first, second)
        write_wav(d / "b.wav", speech(0.7), SR)                            # same name, another size
        third = V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=120)
        self.assertNotEqual(second, third)
        st = os.stat(d / "a.wav")
        os.utime(d / "a.wav", ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        self.assertNotEqual(third, V.BFSVoiceFiles.IS_CHANGED(folder="voice_in", max_total_minutes=120))

    # ---- a recording that is still being copied (1.130.1)

    def aged(self, d, **ages):
        """Writes one recording per name, last changed that many seconds before the returned time."""
        now = 1_800_000_000.0
        for n, age in ages.items():
            write_wav(d / f"{n}.wav", speech(0.5), SR)
            os.utime(d / f"{n}.wav", (now - age, now - age))
        return now

    def test_a_recording_changed_a_moment_ago_stops_the_run_before_anything_is_read(self):
        d = self.recordings()
        now = self.aged(d, a=3600, b=4)
        with patch.object(V, "_now", lambda: now), patch.object(V, "read_audio", side_effect=AssertionError("decoded")), \
                patch.object(V, "media_seconds", side_effect=AssertionError("header read")):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in")
        self.assertEqual(str(cm.exception), "BFS Voice Files: 'b.wav' was changed less than 30 seconds ago and may still be copying. "
                                            "Nothing was loaded. Queue again when nothing in the folder has changed for 30 seconds.")
        self.assertEqual(self.bars, [])                                    # stopped before the first file

    def test_the_wait_is_thirty_seconds(self):
        d = self.recordings()
        now = self.aged(d, a=29)
        with patch.object(V, "_now", lambda: now):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in")
            self.assertIn("may still be copying", str(cm.exception))
        with patch.object(V, "_now", lambda: now + 2):                     # 31 seconds after the last change
            audio, names = V.BFSVoiceFiles().load("voice_in")
        self.assertEqual((names, len(audio)), (["a.wav"], 1))
        self.assertEqual(V.COPYING_S, 30.0)
        self.assertEqual(V.still_copying(str(d), now + 1), [])            # exactly 30 seconds: "less than" no longer holds
        self.assertEqual(V.still_copying(str(d), now + 0.5), ["a.wav"])

    def test_several_fresh_recordings_are_counted_and_the_first_is_named(self):
        d = self.recordings()
        now = self.aged(d, a=2, b=3600, c=10, e=0)
        with patch.object(V, "_now", lambda: now):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in")
        self.assertIn("'a.wav' and 2 more were changed less than 30 seconds ago and may still be copying.", str(cm.exception))
        self.assertNotIn("b.wav", str(cm.exception))
        self.assertEqual(V.still_copying(str(d), now), ["a.wav", "c.wav", "e.wav"])
        self.assertEqual(V.still_copying(str(d / "gone"), now), [])                     # a missing folder is the reader's to report

    def test_two_fresh_recordings_are_worded_as_two(self):
        d = self.recordings()
        now = self.aged(d, a=2, b=5, c=3600)
        with patch.object(V, "_now", lambda: now):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in")
        self.assertIn("'a.wav' and 1 more were changed less than 30 seconds ago", str(cm.exception))

    def test_a_copy_under_another_name_stops_the_run_too(self):
        # rsync writes '.c.mp3.Xy12Ab', WinSCP 'c.mp3.filepart', a browser 'c.mp3.part': the recording is not there yet
        for partial in (".c.wav.Xy12Ab", "c.wav.filepart", "c.wav.part"):
            with self.subTest(partial=partial):
                d = self.recordings("in_" + partial.strip(".").replace(".", "_"))
                now = self.aged(d, a=3600, b=3600)
                (d / partial).write_bytes(b"half a recording")
                os.utime(d / partial, (now - 1, now - 1))
                with patch.object(V, "_now", lambda: now), patch.object(V, "read_audio", side_effect=AssertionError("decoded")):
                    with self.assertRaises(ValueError) as cm:
                        V.BFSVoiceFiles().load(d.name)
                self.assertIn(f"'{partial}' was changed less than 30 seconds ago and may still be copying.", str(cm.exception))
                with patch.object(V, "_now", lambda: now + 60):
                    self.assertEqual(V.BFSVoiceFiles().load(d.name)[1], ["a.wav", "b.wav"])

    def test_a_file_that_is_no_recording_stops_the_run_too(self):
        # the cost of looking at every file: a note saved a moment ago, a browser's 'Unconfirmed 4711.crdownload'
        d = self.recordings()
        now = self.aged(d, a=3600)
        for other, data in (("notes.txt", b"x"), ("Unconfirmed 4711.crdownload", b"half"), ("empty.bin", b"")):
            with self.subTest(other=other):
                (d / other).write_bytes(data)
                os.utime(d / other, (now - 1, now - 1))
                with patch.object(V, "_now", lambda: now):
                    with self.assertRaises(ValueError) as cm:
                        V.BFSVoiceFiles().load("voice_in")
                self.assertIn(f"'{other}' was changed less than 30 seconds ago", str(cm.exception))
                os.remove(d / other)

    def test_fresh_files_are_named_in_name_order_whatever_their_case(self):
        d = self.recordings()
        now = self.aged(d, b=1, C=1, a=1, Z=1)
        self.assertEqual(V.still_copying(str(d), now), ["a.wav", "b.wav", "C.wav", "Z.wav"])
        with patch.object(V.os, "listdir", lambda folder: ["Z.wav", "C.wav", "b.wav", "a.wav"]):     # a drive lists in any order
            self.assertEqual(V.still_copying(str(d), now), ["a.wav", "b.wav", "C.wav", "Z.wav"])

    def test_a_name_that_is_gone_before_it_is_looked_at_is_passed_over(self):
        d = self.recordings()
        now = self.aged(d, a=3600, b=4)
        seen = sorted(os.listdir(d)) + [".c.wav.Xy12Ab"]                  # renamed at the end of its copy, a moment ago
        with patch.object(V.os, "listdir", lambda folder: seen):
            self.assertEqual(V.still_copying(str(d), now), ["b.wav"])

    def test_a_subfolder_never_stops_the_run(self):
        d = self.recordings()
        now = self.aged(d, a=3600)
        (d / "sub").mkdir()
        (d / "sub" / "inner.wav").write_bytes(b"x")
        for p in (d / "sub" / "inner.wav", d / "sub"):                     # only the files directly in the folder are read
            os.utime(p, (now - 1, now - 1))
        with patch.object(V, "_now", lambda: now):
            self.assertEqual(V.still_copying(str(d), now), [])
            self.assertEqual(V.BFSVoiceFiles().load("voice_in")[1], ["a.wav"])

    def test_a_full_path_is_checked_like_a_plain_name(self):
        d = self.tmp / "elsewhere"
        d.mkdir()
        now = self.aged(d, a=4)
        with patch.object(V, "_now", lambda: now):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load(str(d))
            self.assertIn("may still be copying", str(cm.exception))
        with patch.object(V, "_now", lambda: now + 60):
            self.assertEqual(V.BFSVoiceFiles().load(str(d))[1], ["a.wav"])

    def test_the_tooltip_says_that_a_fresh_file_stops_the_run(self):
        tip = V.BFSVoiceFiles.INPUT_TYPES()["required"]["folder"][1]["tooltip"]
        self.assertIn("A file changed less than 30 seconds ago stops the run: it may still be copying.", tip)

    def test_a_clock_that_runs_ahead_is_fresh_too_but_a_date_far_ahead_never_blocks(self):
        d = self.recordings()
        now = self.aged(d, a=-10)                                          # a network drive whose clock is 10 seconds ahead
        with patch.object(V, "_now", lambda: now):
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in")
        self.assertIn("'a.wav' was changed less than 30 seconds ago", str(cm.exception))
        for ahead, stops in ((29, True), (31, False), (86400, False)):      # a wrong date on the file would wait for ever
            os.utime(d / "a.wav", (now + ahead, now + ahead))
            self.assertEqual(V.still_copying(str(d), now), ["a.wav"] if stops else [], ahead)
        with patch.object(V, "_now", lambda: now):
            self.assertEqual(len(V.BFSVoiceFiles().load("voice_in")[0]), 1)

    def test_a_recording_written_just_now_is_refused_by_the_real_clock(self):
        d = self.recordings()
        write_wav(d / "a.wav", speech(0.5), SR)
        with patch.object(V, "_now", self.real_now):                       # no stand-in: the clock the node runs with
            self.assertLess(abs(V._now() - time.time()), 5.0)
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceFiles().load("voice_in")
        self.assertIn("may still be copying", str(cm.exception))
        self.assertEqual(len(V.BFSVoiceFiles().load("voice_in")[0]), 1)    # the same file, an hour later

    def test_plain_name_is_inside_the_input_folder_full_path_as_given(self):
        base = str(self.tmp / "input")
        self.assertEqual(V.resolve_folder("  'voice_in'  ", base), os.path.normpath(os.path.join(base, "voice_in")))
        self.assertEqual(V.resolve_folder('"sub/voice"', base), os.path.normpath(os.path.join(base, "sub", "voice")))
        elsewhere = str(self.tmp / "elsewhere")
        self.assertEqual(V.resolve_folder(f' "{elsewhere}" ', base), os.path.normpath(elsewhere))
        self.assertEqual(V.resolve_folder("", base), "")


class CutTest(unittest.TestCase):
    def spans(self, rec, sr=SR):
        return [(c["start"] / sr, c["end"] / sr) for c in rec["candidates"]]

    def test_silence_gives_no_clips(self):
        rec = cut(silence(10))
        self.assertEqual((rec["candidates"], rec["formed"]), ([], 0))
        self.assertIn("too quiet", rec["note"])
        rec = cut(cat(silence(3), speech(0.1), silence(3)))          # a click is not speech
        self.assertEqual((rec["candidates"], rec["formed"], rec["dropped"]), ([], 0, []))
        self.assertIn("nothing long enough to be speech", rec["note"])
        rec = cut(cat(speech(4), silence(2), speech(0.1), silence(2), speech(4, 330)))
        self.assertEqual((len(rec["candidates"]), rec["formed"], rec["dropped"]), (2, 2, []))

    def test_a_few_words_in_a_long_quiet_recording_are_found(self):
        rec = cut(cat(silence(120), speech(5), silence(120)))             # the voice is 2 % of the recording
        self.assertEqual(len(rec["candidates"]), 1)
        self.assertAlmostEqual(rec["candidates"][0]["start"] / SR, 119.9, delta=0.05)
        self.assertAlmostEqual(rec["speech"], 5.0, delta=0.1)
        hum = speech(125, 150, level=0.3 * 10 ** (-45 / 20))              # the same with a hum 45 dB under the voice all along
        hum[60 * SR:65 * SR] += speech(5)
        rec = cut(hum)
        self.assertEqual(len(rec["candidates"]), 1)
        self.assertAlmostEqual(rec["candidates"][0]["start"] / SR, 59.9, delta=0.05)
        self.assertTrue(40 < rec["pause_db"] < 50, rec["pause_db"])

    def test_a_clip_that_is_mostly_pauses_is_dropped(self):
        parts = [p for _ in range(5) for p in (speech(0.2), silence(0.9))]
        rec = cut(cat(*parts))
        self.assertEqual(rec["candidates"], [])
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["mostly silence", "too short"])   # four sounds, then the fifth alone
        self.assertEqual(rec["formed"], 2)
        self.assertAlmostEqual(rec["dropped"][0]["end"] - rec["dropped"][0]["start"], 3.7, delta=0.1)

    def test_silence_db_decides_what_counts_as_a_pause(self):
        hum = speech(1.5, 150, level=0.3 * 10 ** (-30 / 20))           # background 30 dB under the voice
        x = cat(speech(4), hum, speech(4, 330))
        self.assertEqual(len(cut(x, silence_db=35.0)["candidates"]), 1)    # not quiet enough to be a pause: one clip
        rec = cut(x, silence_db=25.0)
        self.assertEqual(len(rec["candidates"]), 2)
        self.assertTrue(28 < rec["pause_db"] < 36, rec["pause_db"])
        self.assertGreater(cut(cat(speech(4), silence(1.5), speech(4, 330)))["pause_db"], 60)

    def test_an_over_long_phrase_is_cut_at_its_longest_pause(self):
        rec = cut(cat(speech(5), silence(0.25), speech(5, 330), silence(0.15), speech(4, 440)))
        spans = [(c["start"] / SR, c["end"] / SR) for c in rec["candidates"]]
        self.assertEqual(len(spans), 2)
        self.assertAlmostEqual(spans[0][1], 5.1, delta=0.06)               # the 0.25 s pause, not the later 0.15 s one
        self.assertAlmostEqual(spans[1][0], 5.15, delta=0.06)
        self.assertAlmostEqual(spans[1][1], 14.4, delta=0.06)

    def test_cuts_at_pauses_and_every_clip_is_within_min_and_max(self):
        x = cat(silence(0.4), speech(4), silence(0.7), speech(6), silence(0.7), speech(5), silence(0.7), speech(3.5), silence(0.4))
        rec = cut(x)
        spans = self.spans(rec)
        self.assertEqual(len(spans), 4)
        for a, b in spans:
            self.assertGreaterEqual(b - a, 3.0)
            self.assertLessEqual(b - a, 12.0)
        for (a, b), want in zip(spans, (4, 6, 5, 3.5)):
            self.assertAlmostEqual(b - a, want + 0.3, delta=0.08)       # the phrase with its 0.1 s + 0.2 s of padding
        self.assertAlmostEqual(rec["speech"], 18.5, delta=0.2)
        self.assertEqual(rec["dropped"], [])

    def test_long_speech_is_cut_at_short_pauses_never_inside_sound(self):
        parts, gaps, t = [], [], 0.0
        for _ in range(12):
            parts += [speech(2.5), silence(0.15)]
            gaps.append((t + 2.5, t + 2.65))
            t += 2.65
        x = cat(*parts)
        rec = cut(x)
        spans = self.spans(rec)
        self.assertGreaterEqual(len(spans), 3)
        self.assertEqual(rec["dropped"], [])
        for a, b in spans:
            self.assertLessEqual(b - a, 12.0)
            self.assertGreaterEqual(b - a, 3.0)
            for edge in (a, b):
                inside_a_gap = any(g0 - 0.005 <= edge <= g1 + 0.005 for g0, g1 in gaps) or edge < 0.01
                self.assertTrue(inside_a_gap, f"clip edge at {edge:.3f} s is inside sound")
        self.assertGreater(sum(b - a for a, b in spans), 0.95 * 12 * 2.5)       # nothing of the speech was lost

    def test_speech_with_no_pause_is_dropped_and_the_next_phrase_survives(self):
        rec = cut(cat(speech(25), silence(1.0), speech(5, 330), silence(0.3)))
        spans = self.spans(rec)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 25.9, delta=0.05)
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["no pause to cut at"])
        self.assertAlmostEqual(rec["dropped"][0]["end"] - rec["dropped"][0]["start"], 25.0, delta=0.1)
        self.assertEqual((rec["formed"], rec["discarded"]), (1, 1))

    def test_no_long_silence_at_either_end(self):
        x = cat(silence(3), speech(5), silence(2), speech(5, 330), silence(3))
        rec = cut(x)
        self.assertEqual(len(rec["candidates"]), 2)
        for c in rec["candidates"]:
            pcm = V.level_clip(c["audio"], c["rms_db"], SR).numpy()
            head, tail = edges(pcm, SR)
            self.assertLess(head, 0.35)
            self.assertLess(tail, 0.35)
            self.assertGreater(tail, 0.1)                               # but the last sound is not cut off either

    def test_clips_do_not_overlap_and_follow_the_recording(self):
        x = cat(speech(4), silence(0.35), speech(9), silence(0.32), speech(7), silence(0.4), speech(4))
        spans = self.spans(cut(x))
        self.assertGreaterEqual(len(spans), 3)
        for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
            self.assertLessEqual(b0, a1)
            self.assertLess(a0, a1)

    def test_short_phrases_join_a_neighbour_or_are_dropped_as_too_short(self):
        rec = cut(cat(speech(1.0), silence(0.4), speech(1.5), silence(0.4), speech(1.2), silence(2.5), speech(1.0), silence(2.5)))
        spans = self.spans(rec)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][1] - spans[0][0], 4.5 + 0.2, delta=0.08)      # starts with the recording: no head room
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["too short"])

    def test_level_is_evened_out_and_peaks_stay_under_the_ceiling(self):
        for level in (0.5, 0.02):
            rec = cut(cat(silence(0.5), speech(6, level=level), silence(0.5)))
            self.assertEqual(len(rec["candidates"]), 1, level)
            c = rec["candidates"][0]
            pcm = V.level_clip(c["audio"], c["rms_db"], SR).double() / 32767
            body = pcm[int(0.5 * SR):-int(0.5 * SR)]
            self.assertAlmostEqual(10 * math.log10(float((body ** 2).mean())), -20.0, delta=1.0)
            self.assertLessEqual(float(pcm.abs().max()), 10 ** (-1 / 20) + 1e-4)
        loud = V.level_clip(torch.ones(1000) * 0.5, -40.0, SR)             # the gain wanted would clip: the peak rules
        self.assertAlmostEqual(float(loud.abs().max()) / 32767, 10 ** (-1 / 20), places=3)
        self.assertIsNone(V.level_clip(torch.ones(1000) * 0.001, -55.0, SR))   # more than 30 dB of gain: too quiet
        flat = V.level_clip(torch.ones(1600) * 0.5, -6.0206, SR)              # a short fade at both ends, nothing else
        self.assertEqual((int(flat[0]), int(flat[-1])), (0, 0))
        self.assertAlmostEqual(int(flat[80]) / 32767, 0.05, delta=0.002)
        self.assertEqual(flat[160:-160].unique().tolist(), [3277])
        self.assertEqual(flat.dtype, torch.int16)

    def test_a_recording_that_is_too_quiet_gives_nothing(self):
        rec = cut(cat(silence(1), speech(6, level=0.001), silence(1)))
        self.assertEqual(rec["candidates"], [])
        self.assertIn("too quiet", rec["note"])
        rec = cut(speech(6, sr=8000), 8000)
        self.assertEqual((rec["candidates"], rec["note"]), ([], "sample rate below 16 kHz"))

    def test_distorted_clip_is_dropped(self):
        rec = cut(cat(silence(0.5), (speech(6, level=1.0) * 4).clamp(-1, 1), silence(0.5)))
        self.assertEqual(rec["candidates"], [])
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["distorted (clipped)"])

    def test_a_gap_longer_than_a_second_never_ends_up_inside_a_clip(self):
        rec = cut(cat(speech(4), silence(1.2), speech(4, 330)))
        spans = self.spans(rec)
        self.assertEqual(len(spans), 2)
        self.assertLess(spans[0][1], 4.6)
        self.assertGreater(spans[1][0], 4.8)
        rec = cut(cat(speech(2), silence(1.2), speech(2)))                 # each side too short alone: not joined
        self.assertEqual(self.spans(rec), [])
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["too short", "too short"])
        joined = cut(cat(speech(2), silence(0.8), speech(2)))               # a pause under a second is kept inside
        self.assertEqual(len(self.spans(joined)), 1)

    # ---- after review 1

    def test_a_voice_on_one_channel_only_is_found(self):
        rec = cut(torch.stack([silence(5.5), cat(speech(5), silence(0.5))]))
        self.assertEqual(len(rec["candidates"]), 1)
        audio = rec["candidates"][0]["audio"]
        self.assertEqual(tone_of(audio.numpy(), SR), 220)
        self.assertAlmostEqual(float(audio.abs().max()), 0.15, delta=0.01)      # the two channels mixed, not one of them

    def test_the_pause_threshold_never_goes_under_the_floor(self):
        hum = speech(1.5, 150, level=2.5e-4)                                    # about -75 dB: under the -60 dB floor
        rec = cut(cat(speech(4, level=0.03), hum, speech(4, 330, level=0.03)), silence_db=60.0)
        self.assertEqual(len(rec["candidates"]), 2)

    def test_the_level_is_that_of_the_speech_not_of_the_pauses(self):
        x = cat(speech(1.5), silence(0.9), speech(1.5), silence(0.9), speech(1.5))
        rec = cut(x)
        self.assertEqual(len(rec["candidates"]), 1)                             # the first two phrases; the third alone is too short
        c = rec["candidates"][0]
        self.assertEqual((c["start"], [d["reason"] for d in rec["dropped"]]), (0, ["too short"]))
        pcm = V.level_clip(c["audio"], c["rms_db"], SR).double() / 32767
        spoken = torch.cat([pcm[int(0.1 * SR):int(1.4 * SR)], pcm[int(2.5 * SR):int(3.8 * SR)]])
        self.assertAlmostEqual(10 * math.log10(float((spoken ** 2).mean())), -20.0, delta=0.5)

    def test_silence_at_the_very_start_or_end_of_a_file_is_not_speech(self):
        rec = cut(cat(silence(0.2), speech(4), silence(0.25)))
        c = rec["candidates"][0]
        self.assertAlmostEqual(c["start"] / SR, 0.1, delta=0.03)                # 0.1 s of room, not the 0.2 s there is
        self.assertAlmostEqual(c["end"] / SR, 4.4, delta=0.03)
        self.assertAlmostEqual(rec["speech"], 4.0, delta=0.05)

    def test_a_pause_that_straddles_the_longest_length_is_still_a_place_to_cut(self):
        rec = cut(cat(speech(11.6), silence(0.2), speech(3.5, 330)))            # the pause starts within 11.7 s and ends after
        spans = self.spans(rec)
        self.assertEqual((len(spans), rec["dropped"]), (2, []))
        self.assertAlmostEqual(spans[0][1], 11.7, delta=0.05)
        self.assertAlmostEqual(spans[1][0], 11.7, delta=0.05)

    def test_of_two_equal_pauses_the_later_one_is_the_cut(self):
        spans = self.spans(cut(cat(speech(4), silence(0.2), speech(4, 330), silence(0.2), speech(5, 440))))
        self.assertEqual(len(spans), 2)
        self.assertAlmostEqual(spans[0][1], 8.3, delta=0.05)
        self.assertAlmostEqual(spans[1][1] - spans[1][0], 5.1, delta=0.05)

    def test_a_cut_is_not_made_so_early_that_the_start_is_lost(self):
        x = cat(speech(1.0), silence(0.28), speech(9.72, 330), silence(0.15), speech(1.35, 440), silence(0.15), speech(3.35, 550))
        rec = cut(x)                                                            # pauses at 1.0 s (the longest), 11.0 s and 12.5 s
        spans = self.spans(rec)
        self.assertEqual(rec["dropped"], [])
        self.assertEqual(len(spans), 2)
        self.assertAlmostEqual(spans[0][0], 0.0, delta=0.01)
        self.assertAlmostEqual(spans[0][1], 11.07, delta=0.05)

    def test_a_dip_shorter_than_a_pause_is_not_a_place_to_cut(self):
        parts = [p for _ in range(5) for p in (speech(2.9), silence(0.05))]
        rec = cut(cat(*parts))
        self.assertEqual(rec["candidates"], [])
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["no pause to cut at"])

    def test_pauses_are_not_counted_as_speech(self):
        rec = cut(cat(speech(2), silence(0.35), speech(2), silence(1.1), speech(4, 330)))
        self.assertAlmostEqual(rec["speech"], 8.0, delta=0.1)                   # not 8.35: the 0.35 s pause is a pause
        spans = self.spans(rec)
        self.assertEqual(len(spans), 2)                                         # 1.1 s is over a second: never inside a clip
        self.assertLess(spans[0][1], 4.6)

    def test_a_pause_over_a_second_ends_a_clip_even_a_short_one(self):
        rec = cut(cat(speech(1), silence(1.1), speech(4, 330)))            # 1.1 s: the first second of speech stays alone
        spans = self.spans(rec)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 2.0, delta=0.05)
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["too short"])
        joined = cut(cat(speech(1), silence(0.9), speech(4, 330)))          # 0.9 s is a pause inside a clip
        self.assertEqual((len(self.spans(joined)), joined["dropped"]), (1, []))
        self.assertAlmostEqual(self.spans(joined)[0][0], 0.0, delta=0.01)

    def test_speech_of_just_the_longest_length_is_kept_not_called_too_long(self):
        # with its 0.3 s of room and the 0.03 s the measuring adds, 11.67 s of speech is a clip of exactly max_seconds
        for sr in (16000, 44100, 48000):
            for seconds in (11.60, 11.66, 11.67):
                rec = cut(cat(silence(0.5, sr), speech(seconds, sr=sr), silence(0.5, sr)), sr)
                self.assertEqual((len(rec["candidates"]), rec["dropped"]), (1, []), (sr, seconds))
                c = rec["candidates"][0]
                self.assertLessEqual((c["end"] - c["start"]) / sr, 12.0)
                self.assertAlmostEqual((c["end"] - c["start"]) / sr, seconds + 0.33, delta=0.012)
            for seconds in (11.69, 11.75):
                rec = cut(cat(silence(0.5, sr), speech(seconds, sr=sr), silence(0.5, sr)), sr)
                self.assertEqual([d["reason"] for d in rec["dropped"]], ["no pause to cut at"], (sr, seconds))

    def test_sound_that_is_not_numbers_is_said_not_crashed_on(self):
        x = cat(speech(4), silence(1))
        for bad in (float("nan"), float("inf")):
            y = x.clone()
            y[100] = bad
            rec = cut(y)
            self.assertEqual(rec["candidates"], [])
            self.assertIn("values that are not numbers", rec["note"])

    def test_random_recordings_keep_every_rule(self):
        import random
        rng = random.Random(20261130)
        formed = kept = 0
        for it in range(90):
            sr = rng.choice([16000, 16000, 22050, 44100])
            parts, truth, t = [], [], 0                 # truth: the sample ranges that hold sound
            hum = rng.choice([0.0, 0.0, 0.0, 1e-4, 3e-4])
            n = rng.randint(1, 10)
            if rng.random() < 0.5:
                parts.append(silence(rng.choice([0.05, 0.2, 0.5, 2.0]), sr))
                t += len(parts[-1])
            for k in range(n):
                d = rng.choice([0.05, 0.1, 0.16, 0.4, 1.0, 2.0, 3.0, 5.0, 8.0, 11.5, 11.69, 11.7, 13.0, 20.0, rng.uniform(0.2, 14)])
                s = speech(d, rng.choice([180, 220, 330, 440]), sr, rng.choice([0.3, 0.3, 0.1, 0.03, 0.6]))
                parts.append(s)
                truth.append((t, t + len(s)))
                t += len(s)
                g = rng.choice([0.05, 0.11, 0.12, 0.13, 0.2, 0.29, 0.3, 0.31, 0.45, 0.59, 0.6, 0.61, 0.99, 1.0, 1.01, 1.5, 3.0, rng.uniform(0.02, 2.5)])
                if k < n - 1 or rng.random() < 0.6:
                    parts.append(silence(g, sr))
                    t += len(parts[-1])
            x = cat(*parts)
            if hum:
                x = x + hum * torch.sin(2 * math.pi * 100 * torch.arange(len(x)) / sr).float()
            lo = rng.choice([1.0, 2.0, 3.0, 3.0, 5.0])
            hi = max(rng.choice([lo + 2, 8.0, 12.0, 12.0, 15.0, 30.0]), lo + 2, 4.0)
            rec = V.cut_recording(torch.stack([x, x]) if rng.random() < 0.3 else x[None], sr, min_seconds=lo, max_seconds=hi, silence_db=35.0)
            tag = f"recording {it}: {sr} Hz, clips of {lo} to {hi} s"
            self.assertEqual(rec["formed"] + rec["discarded"], len(rec["candidates"]) + len(rec["dropped"]), tag)
            self.assertNotIn("too long", [d["reason"] for d in rec["dropped"]], tag)
            formed, kept = formed + rec["formed"], kept + len(rec["candidates"])
            loud = x.abs().numpy() > max(hum * 3, 1e-3)             # measured apart from the node: where there is sound
            w, last_end = int(0.008 * sr), 0
            for c in rec["candidates"]:
                a, b = c["start"], c["end"]
                at = f"{tag}, clip {a / sr:.3f}-{b / sr:.3f} s"
                self.assertTrue(0 <= a < b <= len(x), at)
                self.assertGreaterEqual(a, last_end, at)            # clips do not share samples
                last_end = b
                self.assertTrue(lo - 1e-9 <= (b - a) / sr <= hi + 1e-9, at)
                self.assertEqual(len(c["audio"]), b - a, at)
                if a > 0:
                    self.assertLessEqual(loud[max(0, a - w):a + w].mean(), 0.2, at + ": starts inside sound")
                if b < len(x):
                    self.assertLessEqual(loud[max(0, b - w):b + w].mean(), 0.2, at + ": ends inside sound")
                on = np.flatnonzero(loud[a:b])
                self.assertTrue(len(on), at)
                self.assertLessEqual(on[0] / sr, 0.33, at + ": silence at the start")
                self.assertLessEqual((b - a - 1 - on[-1]) / sr, 0.33, at + ": silence at the end")
                if len(on) > 1:
                    self.assertLessEqual(np.diff(on).max() / sr, 1.04, at + ": a long pause inside")
                for ts, te in truth:                                # a sound is in a clip whole or not at all
                    self.assertFalse(ts < b and te > a and not (ts >= a and te <= b), at + f": cuts the sound {ts / sr:.3f}-{te / sr:.3f}")
            for d in rec["dropped"]:
                self.assertTrue(0 <= d["start"] < d["end"] <= len(x) / sr + 1e-6, tag)
        self.assertGreater(kept, 60)                                # the run really produced clips to check
        self.assertGreater(formed, kept)

    # ---- speech with no pause kept whole (1.130.0)

    def test_the_cut_of_1_129_2_is_pinned(self):
        want = {16000: [(6240, 89200), (491600, 592160)], 44100: [(17199, 245857), (1354973, 1632141)]}
        for sr, bounds in want.items():
            rec = cut(unbroken_between(sr), sr)
            self.assertEqual([(c["start"], c["end"]) for c in rec["candidates"]], bounds, sr)
            self.assertEqual([d["reason"] for d in rec["dropped"]], ["no pause to cut at"] * 2, sr)
            for d, (a, b) in zip(rec["dropped"], ((5.64, 30.66), (38.29, 65.31))):
                self.assertAlmostEqual(d["start"], a, places=6, msg=sr)
                self.assertAlmostEqual(d["end"], b, places=6, msg=sr)
            self.assertEqual((rec["formed"], rec["discarded"]), (2, 2), sr)

    def assert_same_candidates(self, got, want, tag):
        self.assertEqual(len(got), len(want), tag)
        for a, b in zip(got, want):
            self.assertEqual((a["start"], a["end"], a["rms_db"]), (b["start"], b["end"], b["rms_db"]), tag)
            self.assertTrue(torch.equal(a["audio"], b["audio"]), tag)
            self.assertNotIn("unbroken", a, tag)

    def test_with_the_setting_off_the_cut_is_the_same(self):
        x = unbroken_between()
        base = cut(x)
        for value in (0.0, 0):
            rec = cut(x, keep_unbroken_seconds=value)
            self.assert_same_candidates(rec["candidates"], base["candidates"], value)
            self.assertEqual(rec["dropped"], base["dropped"], value)
            self.assertEqual((rec["formed"], rec["discarded"]), (base["formed"], base["discarded"]), value)
            for rec_ in (base, rec):
                self.assertFalse([e for e in rec_["candidates"] + rec_["dropped"] if "unbroken" in e], value)

    def test_unbroken_speech_between_clips_is_kept_whole_and_the_clips_stay_as_they_were(self):
        for sr in (16000, 44100):
            x = unbroken_between(sr)
            off, on = cut(x, sr), cut(x, sr, keep_unbroken_seconds=26.0)
            self.assertEqual(len(on["candidates"]), 3, sr)
            self.assert_same_candidates(on["candidates"][:2], off["candidates"], sr)
            whole = on["candidates"][2]
            self.assertIs(whole["unbroken"], True)
            self.assertGreaterEqual(whole["start"], off["candidates"][0]["end"], sr)      # between the two clips, touching at most
            self.assertLessEqual(whole["end"], off["candidates"][1]["start"], sr)
            if sr == 16000:
                self.assertEqual((whole["start"], whole["end"]), (89200, 491600))
            self.assertEqual(len(whole["audio"]), whole["end"] - whole["start"], sr)
            self.assertTrue(torch.equal(whole["audio"], x[whole["start"]:whole["end"]]), sr)
            self.assertEqual([(d["reason"], round(d["end"] - d["start"])) for d in on["dropped"]], [("no pause to cut at", 27)], sr)
            spans = sorted((c["start"], c["end"]) for c in on["candidates"])
            for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
                self.assertLessEqual(b0, a1, sr)                                            # no two share a sample
        x = cat(silence(0.5), speech(5), silence(0.4), speech(25, 330), silence(0.4), speech(6, 440), silence(0.5))
        off, on = cut(x), cut(x, keep_unbroken_seconds=26.0)
        whole = [c for c in on["candidates"] if c.get("unbroken")]
        self.assertEqual(len(whole), 1)
        core = off["dropped"][0]
        self.assertEqual(core["reason"], "no pause to cut at")
        self.assertEqual(whole[0]["start"], round(core["start"] * SR) - int(0.1 * SR))     # its 0.1 s of room before
        self.assertTrue(0 < whole[0]["end"] - round(core["end"] * SR) <= int(0.2 * SR))   # and up to 0.2 s after (halfway to the next)
        self.assertLessEqual(whole[0]["end"], on["candidates"][1]["start"])
        self.assertAlmostEqual((whole[0]["end"] - whole[0]["start"]) / SR, 25.31, delta=0.012)

    def test_the_longest_unbroken_length_counts_the_samples_of_the_clip(self):
        for sr in (16000, 44100):
            limit, got = int(20.0 * sr), {}
            for seconds in (19.5, 19.8, 19.95, 20.05):
                got[seconds] = rec = cut(cat(silence(0.5, sr), speech(seconds, sr=sr), silence(0.5, sr)), sr, keep_unbroken_seconds=20.0)
                for c in rec["candidates"]:
                    self.assertLessEqual(c["end"] - c["start"], limit, (sr, seconds))
            short = got[19.5]["candidates"]
            self.assertEqual(len(short), 1, sr)
            self.assertAlmostEqual((short[0]["end"] - short[0]["start"]) / sr, 19.5 + 0.32, delta=0.012)
            self.assertLess(short[0]["end"] - short[0]["start"], limit, sr)
            for seconds in (19.8, 19.95):
                c = got[seconds]["candidates"]
                self.assertEqual(len(c), 1, (sr, seconds))
                self.assertIs(c[0]["unbroken"], True)
                self.assertEqual(c[0]["end"] - c[0]["start"], limit, (sr, seconds))
            self.assertEqual(got[19.8]["candidates"][0]["start"], short[0]["start"], sr)    # the room at the end gave way first
            self.assertGreater(got[19.95]["candidates"][0]["start"], short[0]["start"], sr)  # then the room at the start
            self.assertEqual(got[20.05]["candidates"], [], sr)
            self.assertEqual([d["reason"] for d in got[20.05]["dropped"]], ["no pause to cut at"], sr)

    def test_unbroken_speech_that_runs_to_the_last_sample_is_not_cut_short(self):
        # the last samples of a file (less than one 10 ms step) are in no frame: they belong to speech that runs to the end
        for sr in (16000, 44100):
            hop, limit = round(sr * V.HOP_S), int(20.0 * sr)
            x = cat(silence(0.5, sr), speech((20 * sr + 37) / sr, sr=sr))                 # A: the ceiling (26 s) leaves room
            self.assertNotEqual(len(x) % hop, 0, sr)
            rec = cut(x, sr, keep_unbroken_seconds=26.0)
            self.assertEqual(len(rec["candidates"]), 1, sr)
            c = rec["candidates"][0]
            self.assertEqual((c["end"], c["unbroken"], rec["dropped"]), (len(x), True, []), sr)
            n = {16000: 319900, 44100: 881600}[sr]                                        # B: the frames fit 20 s, the file does not
            x = cat(silence(0.5, sr), speech(n / sr, sr=sr))
            off = cut(x, sr)
            [d] = off["dropped"]
            core0, core1 = round(d["start"] * sr), round(d["end"] * sr)
            self.assertTrue(len(x) % hop and core1 - core0 <= limit < len(x) - core0, (sr, core0, core1, len(x)))
            rec = cut(x, sr, keep_unbroken_seconds=20.0)
            self.assertEqual(rec["candidates"], [], sr)
            self.assertEqual([(e["start"], e["end"], e["reason"]) for e in rec["dropped"]], [(d["start"], d["end"], "no pause to cut at")], sr)
            self.assertEqual(rec["dropped"], off["dropped"], sr)

    def test_the_ceiling_is_exact_to_the_sample(self):
        for sr in (16000, 44100):
            hop, limit = round(sr * V.HOP_S), int(20.0 * sr)
            fits, over = {16000: (319600, 319760), 44100: (880900, 881300)}[sr]      # speech whose frames span exactly 20 s, one step more
            for n, kept in ((fits, True), (over, False)):
                x = cat(silence(0.5, sr), speech(n / sr, sr=sr), silence(0.5, sr))
                [d] = cut(x, sr)["dropped"]
                self.assertEqual(round(d["end"] * sr) - round(d["start"] * sr), limit + (0 if kept else hop), (sr, n))
                rec = cut(x, sr, keep_unbroken_seconds=20.0)
                self.assertEqual(len(rec["candidates"]), int(kept), (sr, n))
                if kept:
                    c = rec["candidates"][0]
                    self.assertEqual((c["start"], c["end"]), (round(d["start"] * sr), round(d["end"] * sr)), (sr, n))   # no room left
            lead = round(0.5 * sr)                                              # speech to the end of the file: exact to the sample
            core0 = round(cut(cat(silence(0.5, sr), speech(20.5, sr=sr)), sr)["dropped"][0]["start"] * sr)
            for extra, kept in ((0, True), (1, False)):
                x = cat(silence(0.5, sr), speech((core0 + limit + extra - lead) / sr, sr=sr))
                self.assertEqual(len(x) - core0, limit + extra, sr)
                rec = cut(x, sr, keep_unbroken_seconds=20.0)
                self.assertEqual([(c["start"], c["end"]) for c in rec["candidates"]], [(core0, len(x))] if kept else [], (sr, extra))
                self.assertEqual(len(rec["dropped"]), 0 if kept else 1, (sr, extra))

    def test_a_stretch_tried_whole_is_dropped_by_the_same_checks_as_a_clip(self):
        clipped = (speech(20, 330, level=1.0) * 4).clamp(-1, 1)                  # mostly at full scale
        clicks = cat(*[p for _ in range(100) for p in (speech(0.02, 330), silence(0.11))])     # no gap long enough to cut at
        for middle, reason in ((clipped, "distorted (clipped)"), (clicks, "mostly silence")):
            x = cat(silence(0.5), speech(5), silence(1.5), middle, silence(1.5), speech(6, 440), silence(0.5))
            off, on = cut(x), cut(x, keep_unbroken_seconds=26.0)
            [before] = off["dropped"]
            self.assertEqual(before["reason"], "no pause to cut at", reason)
            self.assert_same_candidates(on["candidates"], off["candidates"], reason)          # no clip kept whole; the others as they were
            self.assertEqual(len(on["candidates"]), 2, reason)
            [tried] = on["dropped"]
            self.assertEqual((tried["reason"], tried["unbroken"], tried["quietest_db"]), (reason, True, before["quietest_db"]), reason)
            self.assertTrue(tried["start"] < before["start"] and tried["end"] > before["end"], reason)   # the clip's bounds, with room
            self.assertEqual((on["formed"], on["discarded"]), (off["formed"], off["discarded"]), reason)

    def test_unbroken_speech_over_the_longest_length_stays_dropped_and_the_next_phrase_survives(self):
        x = cat(speech(25), silence(1.0), speech(5, 330), silence(0.3))
        rec = cut(x, keep_unbroken_seconds=20.0)
        spans = self.spans(rec)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 25.9, delta=0.05)
        self.assertEqual([d["reason"] for d in rec["dropped"]], ["no pause to cut at"])
        self.assertAlmostEqual(rec["dropped"][0]["end"] - rec["dropped"][0]["start"], 25.0, delta=0.1)
        self.assertIsInstance(rec["dropped"][0]["quietest_db"], float)
        self.assertEqual((rec["formed"], rec["discarded"]), (1, 1))
        rec = cut(x, keep_unbroken_seconds=26.0)
        self.assertEqual(len(rec["candidates"]), 2)
        whole = rec["candidates"][1]
        self.assertEqual((whole["start"], whole["end"], whole["unbroken"]), (0, 403360, True))
        self.assertEqual(rec["dropped"], [])
        self.assertEqual((rec["formed"], rec["discarded"]), (1, 1))

    def test_the_quietest_moment_of_dropped_speech_is_measured(self):
        dip = steady(0.2, level=0.3 * 10 ** (-28.5 / 20))

        def quietest(*parts):
            rec = cut(cat(silence(0.5), *parts, silence(0.5)))
            self.assertEqual([d["reason"] for d in rec["dropped"]], ["no pause to cut at"])
            return rec["dropped"][0]["quietest_db"]

        self.assertAlmostEqual(quietest(steady(10), dip, steady(10)), 28.5, delta=0.05)
        alone = quietest(steady(20))
        self.assertTrue(0.0 <= alone < 0.05, alone)
        self.assertAlmostEqual(quietest(steady(5), silence(0.08), steady(5), dip, steady(10)), 28.5, delta=0.05)   # shorter than a pause
        self.assertLess(quietest(steady(10), silence(0.11), steady(10)), 4.0)
        x = cat(silence(0.5), steady(10), dip, steady(10), silence(0.5))                # the promise: that figure finds the pause
        rec = cut(x, silence_db=28.0)
        self.assertEqual((len(rec["candidates"]), rec["dropped"]), (2, []))
        self.assertEqual([d["reason"] for d in cut(x, silence_db=29.0)["dropped"]], ["no pause to cut at"])

    def test_random_recordings_with_unbroken_speech_kept_keep_every_rule(self):
        import random
        rng = random.Random(20261207)
        kept_whole, unaccounted = 0, []
        for it in range(120):
            sr = rng.choice([16000, 16000, 22050, 44100])
            parts, truth, t = [], [], 0                 # truth: the sample ranges that hold sound
            hum = rng.choice([0.0, 0.0, 0.0, 1e-4, 3e-4])
            n = rng.randint(1, 6)
            if rng.random() < 0.5:
                parts.append(silence(rng.choice([0.05, 0.2, 0.5, 2.0]), sr))
                t += len(parts[-1])
            for k in range(n):
                d = rng.choice([0.4, 1.0, 3.0, 5.0, 8.0, 11.5, 13.0, 16.0, 20.0, 24.0, 27.0, 29.5, 31.0, rng.uniform(0.2, 31.0)])
                s = speech(d, rng.choice([180, 220, 330, 440]), sr, rng.choice([0.3, 0.3, 0.1, 0.03, 0.6]))
                parts.append(s)
                truth.append((t, t + len(s)))
                t += len(s)
                g = rng.choice([0.05, 0.11, 0.12, 0.13, 0.2, 0.29, 0.3, 0.31, 0.45, 0.6, 1.0, 1.01, 1.5, rng.uniform(0.02, 2.5)])
                if k < n - 1 or rng.random() < 0.6:
                    parts.append(silence(g, sr))
                    t += len(parts[-1])
            x = cat(*parts)
            if hum:
                x = x + hum * torch.sin(2 * math.pi * 100 * torch.arange(len(x)) / sr).float()
            lo = rng.choice([1.0, 2.0, 3.0, 3.0, 5.0])
            hi = max(rng.choice([lo + 2, 8.0, 12.0, 12.0, 15.0, 20.0]), lo + 2, 4.0)
            keep = rng.choice([hi + 0.5, 30.0, round(rng.uniform(hi + 0.5, 30.0) * 2) / 2])
            wave_ = torch.stack([x, x]) if rng.random() < 0.3 else x[None]
            settings = dict(min_seconds=lo, max_seconds=hi, silence_db=35.0)
            off = V.cut_recording(wave_, sr, **settings)
            on = V.cut_recording(wave_, sr, keep_unbroken_seconds=keep, **settings)
            tag = f"recording {it}: {sr} Hz, clips of {lo} to {hi} s, kept whole up to {keep} s"
            limit = int(keep * sr)
            self.assertEqual(on["formed"] + on["discarded"], len(on["candidates"]) + len(on["dropped"]), tag)
            self.assertEqual((on["formed"], on["discarded"]), (off["formed"], off["discarded"]), tag)
            self.assert_same_candidates(on["candidates"][:len(off["candidates"])], off["candidates"], tag)
            spans = sorted((c["start"], c["end"]) for c in on["candidates"])
            for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
                self.assertLessEqual(b0, a1, tag + ": two clips share samples")
            loud = x.abs().numpy() > max(hum * 3, 1e-3)             # measured apart from the node: where there is sound
            w = int(0.008 * sr)
            for c in on["candidates"][len(off["candidates"]):]:
                a, b = c["start"], c["end"]
                at = f"{tag}, kept whole {a / sr:.3f}-{b / sr:.3f} s"
                kept_whole += 1
                self.assertIs(c.get("unbroken"), True, at)
                self.assertTrue(0 <= a < b <= len(x), at)
                self.assertLessEqual(b - a, limit, at)
                self.assertGreaterEqual((b - a) / sr, lo, at)
                self.assertEqual(len(c["audio"]), b - a, at)
                self.assertTrue(0.0 <= c["quietest_db"] < 35.0, at)
                if a > 0:
                    self.assertLessEqual(loud[max(0, a - w):a + w].mean(), 0.2, at + ": starts inside sound")
                if b < len(x):
                    self.assertLessEqual(loud[max(0, b - w):b + w].mean(), 0.2, at + ": ends inside sound")
                for ts, te in truth:                                # a sound is in a clip whole or not at all
                    self.assertFalse(ts < b and te > a and not (ts >= a and te <= b), at + f": cuts the sound {ts / sr:.3f}-{te / sr:.3f}")
            for d in on["dropped"]:
                if "quietest_db" in d:
                    self.assertTrue(0.0 <= d["quietest_db"] < 35.0, tag)
                elif d["reason"] == "no pause to cut at" or d.get("unbroken"):
                    unaccounted.append(f"{tag}: {d} has no quietest_db")
            for d in off["dropped"]:                                # every stretch dropped without the setting is accounted for
                if d["reason"] != "no pause to cut at":
                    continue
                core0, core1 = round(d["start"] * sr), round(d["end"] * sr)
                still = any(e["reason"] == "no pause to cut at" and (e["start"], e["end"]) == (d["start"], d["end"]) for e in on["dropped"])
                whole = any(c.get("unbroken") and c["start"] <= core0 and c["end"] >= core1 for c in on["candidates"])
                tried = any(e.get("unbroken") and round(e["start"] * sr) <= core0 and round(e["end"] * sr) >= core1 for e in on["dropped"])
                if not ((still and core1 - core0 > limit) or whole or tried):
                    unaccounted.append(f"{tag}: {d}")
        self.assertGreater(kept_whole, 50)                          # the run really kept speech whole
        self.assertEqual(unaccounted, [])


class DatasetTest(TempCase):
    def test_writes_wav_and_txt_pairs_named_after_the_recording(self):
        out = self.tmp / "output" / "ds"
        res = build([("interview one.mp3", three_tones()[None], SR), ("notes.m4a", cat(speech(5, 550), silence(0.5))[None], SR)], out)
        names = sorted(n for n in os.listdir(out))
        self.assertEqual(names, ["bfs_voice_dataset.json", "bfs_voice_report.log", "interview_one_0001.txt", "interview_one_0001.wav",
                                 "interview_one_0002.txt", "interview_one_0002.wav", "interview_one_0003.txt",
                                 "interview_one_0003.wav", "notes_0001.txt", "notes_0001.wav"])
        self.assertEqual(res["folder"], os.path.abspath(out))
        self.assertEqual([c["wav"] for c in res["clips"]], [n for n in names if n.endswith(".wav")])
        self.assertEqual((out / "notes_0001.txt").read_text(encoding="utf-8"), "this clip holds a tone of 550 hertz\n")
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual((man["made_by"], man["format"], len(man["clips"])), ("BFS Voice Dataset", 1, 4))
        self.assertEqual(man["clips"][0]["source"], "interview one.mp3")

    def test_wav_header_is_mono_16_bit_at_the_clips_rate(self):
        out = self.tmp / "output" / "ds"
        stereo = torch.stack([three_tones(48000), three_tones(48000)])
        res = build([("low.wav", three_tones(22050)[None], 22050), ("high.wav", stereo, 48000)], out)
        self.assertEqual(len(res["clips"]), 6)
        for c in res["clips"]:
            data, rate, channels, width = read_wav(out / c["wav"])
            self.assertEqual((channels, width), (1, 2))
            self.assertEqual(rate, 22050 if c["source"] == "low.wav" else 48000)
            self.assertEqual(rate, c["sample_rate"])
            self.assertAlmostEqual(len(data) / rate, c["seconds"], places=2)
            self.assertAlmostEqual(c["seconds"], c["end"] - c["start"], places=2)

    def test_each_text_belongs_to_its_own_clip(self):
        out = self.tmp / "output" / "ds"
        res = build([("a.wav", three_tones()[None], SR), ("b.wav", three_tones(22050).flip(0)[None], 22050)], out)
        self.assertEqual(len(res["clips"]), 6)
        tones = []
        for c in res["clips"]:
            data, rate, _, _ = read_wav(out / c["wav"])
            tone = tone_of(data, rate)
            tones.append(tone)
            self.assertEqual((out / c["txt"]).read_text(encoding="utf-8").strip(), f"this clip holds a tone of {tone} hertz")
        self.assertEqual(tones, [220, 330, 440, 440, 330, 220])

    def test_the_engine_hears_exactly_what_is_written(self):
        out = self.tmp / "output" / "ds"
        ear = FakeEar()
        res = build([("a.wav", three_tones()[None], SR)], out, ear)
        self.assertEqual(len(ear.heard), 3)
        for c, heard in zip(res["clips"], ear.heard):
            data, _, _, _ = read_wav(out / c["wav"])
            self.assertEqual(hashlib.sha1(data.astype("<i2").tobytes()).hexdigest(), heard)

    def test_bad_transcripts_are_dropped_with_a_reason(self):
        out = self.tmp / "output" / "ds"
        x = cat(*[p for f in (220, 330, 440, 550, 660) for p in (speech(10, f), silence(1.5))])
        ear = FakeEar([("", None), ("x", None), ("word " * 120, None), ("a perfectly fine sentence for this clip", -2.0),
                       ("  a perfectly   fine sentence\nfor this clip ", -0.2)])
        res = build([("a.wav", x[None], SR)], out, ear)
        self.assertEqual(len(res["clips"]), 1)
        self.assertEqual((out / "a_0001.txt").read_text(encoding="utf-8"), "a perfectly fine sentence for this clip\n")
        self.assertEqual(tone_of(read_wav(out / "a_0001.wav")[0], SR), 660)
        self.assertEqual(res["clips"][0]["confidence"], -0.2)
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual([d["reason"] for d in man["dropped"]],
                         ["no words heard", "text does not fit the clip length", "text does not fit the clip length", "unsure what is said"])
        for reason in ("no words heard 1", "text does not fit the clip length 2", "unsure what is said 1"):
            self.assertIn(reason, res["report"])

    def test_a_phrase_far_quieter_than_the_rest_is_dropped_as_too_quiet(self):
        x = cat(speech(4, level=0.5), silence(1.5), speech(4, 330, level=0.003), silence(0.5))     # 44 dB apart
        res = build([("a.wav", x[None], SR)], self.tmp / "output" / "ds", silence_db=60.0)
        self.assertEqual([c["wav"] for c in res["clips"]], ["a_0001.wav"])
        self.assertEqual(res["recordings"][0]["dropped"], 1)
        self.assertRegex(res["report"], r"dropped 1: too quiet 1")
        self.assertRegex(res["report"], r"00:05\.4-00:09\.\d  too quiet \(4\.\d s\)")

    def test_same_name_twice_and_odd_characters_get_distinct_safe_names(self):
        self.assertEqual(V.unique_prefixes(["My Voice (1).wav", "my voice (1).mp3", "My Voice (1).wav", "///", "ünï.wav", "a" * 90 + ".wav"]),
                         ["My_Voice_1", "my_voice_1_2", "My_Voice_1_3", "audio", "n", "a" * 60])
        out = self.tmp / "output" / "ds"
        one = cat(speech(4), silence(0.5))[None]
        res = build([("take.wav", one, SR), ("take.mp3", one, SR)], out)
        self.assertEqual([c["wav"] for c in res["clips"]], ["take_0001.wav", "take_2_0001.wav"])

    def test_names_and_recordings_must_match_in_number(self):
        node = V.BFSVoiceDataset()
        a = {"waveform": three_tones()[None, None], "sample_rate": SR}
        with self.assertRaises(ValueError) as cm:
            node.build(["ds"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0], audio=[a, a, a, a], names=["a", "b", "c"])
        self.assertIn("3 names for 4 recordings", str(cm.exception))
        self.assertFalse((self.tmp / "output" / "ds").exists())

    def test_report_numbers_add_up(self):
        out = self.tmp / "output" / "ds"
        a = cat(speech(4), silence(1.5), speech(1), silence(1.5), speech(25), silence(1.2), speech(5, 330), silence(1.5), speech(6, 440))
        b = cat(speech(5, 550), silence(2), speech(2), silence(2))
        res = build([("a.wav", a[None], SR), ("b.wav", b[None], SR)], out, FakeEar([None, ("", None)]))
        kept = dropped = 0
        for r in res["recordings"]:
            self.assertEqual(r["kept"] + r["dropped"], r["formed"] + r["discarded"], r)
            kept, dropped = kept + r["kept"], dropped + r["dropped"]
        self.assertEqual((kept, dropped), (len(res["clips"]), 4))
        self.assertEqual([(r["name"], r["kept"], r["dropped"], r["discarded"]) for r in res["recordings"]],
                         [("a.wav", 2, 3, 1), ("b.wav", 1, 1, 0)])
        self.assertIn(f"Kept 3 clips", res["report"])
        self.assertIn("One pass over these clips = 3 training steps.", res["report"])
        self.assertIn("no pause to cut at 1", res["report"])
        self.assertEqual((out / "bfs_voice_report.log").read_text(encoding="utf-8").strip(), res["report"])
        self.assertNotIn("Warnings:", res["report"])
        self.assertIn("Dropped (first 4 of 4):", res["report"])
        listed = res["report"].split("Dropped (first 4 of 4):\n")[1].split("\n\n")[0].splitlines()
        self.assertEqual([" ".join(line.split()) for line in listed],             # in the order of each recording
                         ["a.wav 00:05.4-00:06.7 too short (1.3 s)", "a.wav 00:08.0-00:33.0 no pause to cut at (25.0 s), quietest moment 1 dB below the voice",
                          "a.wav 00:34.1-00:39.4 no words heard (5.3 s)", "b.wav 00:06.9-00:09.2 too short (2.3 s)"])

    def test_report_warns_when_background_is_left_under_the_voice(self):
        hum = speech(1.5, 150, level=0.3 * 10 ** (-30 / 20))
        res = build([("noisy.wav", cat(speech(4), hum, speech(4, 330))[None], SR), ("mute.wav", silence(5)[None], SR)],
                    self.tmp / "output" / "ds", silence_db=25.0)
        self.assertEqual(len(res["clips"]), 2)
        self.assertRegex(res["report"], r"Warnings:\n  noisy\.wav: the pauses are not quiet \(3\d dB below the voice\)\. Background sound is left")
        self.assertIn("mute.wav: nothing used, no usable voice (too quiet).", res["report"])
        self.assertRegex(res["report"], r"noisy\.wav\s+in 0:10  speech found 0:08  kept 0:08 in 2 clips  dropped 0  pauses 3\d dB below the voice")

    def test_no_clip_at_all_raises_and_writes_nothing(self):
        out = self.tmp / "output" / "ds"
        with self.assertRaises(ValueError) as cm:
            build([("quiet.wav", silence(8)[None], SR)], out)
        self.assertIn("no clip could be made", str(cm.exception))
        self.assertIn("quiet.wav", str(cm.exception))
        self.assertEqual(os.listdir(out), [])
        with self.assertRaises(ValueError) as cm:
            build([], out)
        self.assertIn("no audio is connected", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            build([("a.wav", three_tones()[None], SR)], out, min_seconds=5.0, max_seconds=6.0)
        self.assertIn("at least 2 more", str(cm.exception))

    def test_preview_is_made_of_kept_clips_only(self):
        out = self.tmp / "output" / "ds"
        res = build([("a.wav", three_tones()[None], SR)], out, FakeEar([None, ("", None), None]))
        wave_, rate = res["preview"]
        first, _, _, _ = read_wav(out / "a_0001.wav")
        second, _, _, _ = read_wav(out / "a_0002.wav")
        self.assertEqual(rate, SR)
        self.assertEqual(len(wave_), len(first) + int(0.4 * SR) + len(second))
        self.assertTrue(torch.equal((wave_[:len(first)] * 32767).round().short(), torch.from_numpy(first.copy())))
        self.assertEqual(tone_of(wave_[-len(second):].numpy(), SR), 440)       # the dropped 330 Hz clip is not in it
        many = [(speech(1.0, 200 + 20 * k), SR) for k in range(30)]
        wave_, rate = V.make_preview(many)
        self.assertEqual(len(wave_), 8 * SR + 7 * int(0.4 * SR))
        step = SR + int(0.4 * SR)                                            # spread over the set, both ends in it
        self.assertEqual([tone_of(wave_[k * step:k * step + SR].numpy(), SR) for k in range(8)],
                         [200 + 20 * i for i in V.spread(30)])
        self.assertEqual((V.spread(30)[0], V.spread(30)[-1], V.spread(3), V.spread(1), V.spread(0)), (0, 29, [0, 1, 2], [0], []))
        self.assertLessEqual(len(V.make_preview([(speech(40.0), SR)] * 5)[0]), 90 * SR)
        mixed = V.make_preview([(speech(1.0), SR), (speech(1.0, sr=48000), 48000), (speech(1.0, 440), SR)])
        self.assertEqual((mixed[1], len(mixed[0])), (SR, 2 * SR + int(0.4 * SR)))       # one preview has one rate
        two = build([("low.wav", cat(speech(4), silence(0.5))[None], SR), ("high.wav", cat(speech(4, 440, 48000), silence(0.5, 48000))[None], 48000),
                     ("low2.wav", cat(speech(4, 330), silence(0.5))[None], SR)], self.tmp / "output" / "two")
        on_disk = [len(read_wav(self.tmp / "output" / "two" / n)[0]) for n in ("low_0001.wav", "low2_0001.wav")]
        self.assertEqual((two["preview"][1], len(two["preview"][0])), (SR, sum(on_disk) + int(0.4 * SR)))    # not the 48 kHz clip
        self.assertEqual(tone_of(two["preview"][0][-3 * SR:].numpy(), SR), 330)

    def test_the_report_lists_at_most_forty_dropped_clips_and_the_commonest_reason_first(self):
        parts = [p for _ in range(45) for p in (speech(1), silence(1.5))] + [speech(4, 330), silence(1.5), speech(25, 440), silence(0.5)]
        res = build([("many.wav", cat(*parts)[None], SR)], self.tmp / "output" / "ds")
        self.assertIn("dropped 46: too short 45, no pause to cut at 1", res["report"])
        self.assertIn("Dropped (first 40 of 46):", res["report"])
        listed = res["report"].split("Dropped (first 40 of 46):\n")[1].split("\n\n")[0].splitlines()
        self.assertEqual(len(listed), 40)
        man = json.loads((self.tmp / "output" / "ds" / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(len(man["dropped"]), 46)                           # the list has them all

    def test_two_recordings_with_one_name_are_counted_apart(self):
        a, b = three_tones()[None], cat(speech(5, 550), silence(0.5))[None]
        res = build([("same.wav", a, SR), ("same.wav", b, SR)], self.tmp / "output" / "ds")
        self.assertEqual([(r["name"], r["kept"], r["formed"]) for r in res["recordings"]], [("same.wav", 3, 3), ("same.wav", 1, 1)])
        self.assertRegex(res["report"], r"same\.wav  in 0:17  speech found 0:13  kept 0:14 in 3 clips")
        self.assertRegex(res["report"], r"same\.wav  in 0:06  speech found 0:05  kept 0:05 in 1 clips")
        self.assertEqual([c["wav"] for c in res["clips"]], ["same_0001.wav", "same_0002.wav", "same_0003.wav", "same_2_0001.wav"])
        self.assertEqual([c["recording"] for c in res["clips"]], [0, 0, 0, 1])

    def test_a_confidence_that_is_not_a_number_is_not_trusted_and_is_said(self):
        res = build([("a.wav", three_tones()[None], SR)], self.tmp / "output" / "ds",
                    FakeEar([("a fine text for this clip here", float("nan")), ("a fine text for this clip here", float("nan"))]))
        self.assertEqual([c["confidence"] for c in res["clips"]], [None, None, None])
        self.assertEqual(res["report"].count("confidence was not measured for some clips"), 1)

    def test_recordings_are_never_touched(self):
        d = self.recordings()
        write_wav(d / "a.wav", three_tones(), SR)
        write_wav(d / "b.wav", torch.stack([three_tones(22050)] * 2), 22050)
        before = {n: (sha1_of(d / n), os.stat(d / n).st_mtime_ns) for n in os.listdir(d)}
        audio, names = V.BFSVoiceFiles().load("voice_in")
        with patch.object(V, "_make_transcriber", lambda model, language: FakeEar()):
            out = V.BFSVoiceDataset().build(["ds"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0], audio=audio, names=names)
        self.assertEqual(out["result"][3], 6)
        self.assertEqual([(b.total, b.done) for b in self.bars], [(2, 2), (6, 6)])      # one step per file, then per clip
        self.assertEqual(len(self.interrupt_checks), 2 + 2 + 6)                        # per file read, per recording cut, per clip
        self.assertEqual(before, {n: (sha1_of(d / n), os.stat(d / n).st_mtime_ns) for n in os.listdir(d)})
        self.assertEqual(sorted(os.listdir(d)), ["a.wav", "b.wav"])

    # ---- speech with no pause kept whole (1.130.0)

    def clip_files(self, folder):
        return sorted(n for n in os.listdir(folder) if n.endswith((".wav", ".txt")))

    def manifest(self, folder):
        return json.loads((Path(folder) / "bfs_voice_dataset.json").read_text(encoding="utf-8"))

    def test_with_the_setting_off_the_files_are_the_same(self):
        items = [("a.wav", unbroken_between()[None], SR)]
        one, two = self.tmp / "output" / "one", self.tmp / "output" / "two"
        first = build(items, one)
        second = build(items, two, keep_unbroken_seconds=0.0)
        self.assertEqual(self.clip_files(one), ["a_0001.txt", "a_0001.wav", "a_0002.txt", "a_0002.wav"])
        self.assertEqual(self.clip_files(one), self.clip_files(two))
        for n in self.clip_files(one):
            self.assertEqual((one / n).read_bytes(), (two / n).read_bytes(), n)
        self.assertEqual(self.manifest(one)["clips"], self.manifest(two)["clips"])
        self.assertEqual(first["report"].splitlines()[2:], second["report"].splitlines()[2:])     # all but the time and the folder
        self.assertNotIn("kept whole", first["report"].lower())

    def test_clips_kept_whole_are_named_after_the_others_and_heard_as_written(self):
        items = [("a.wav", unbroken_between()[None], SR)]
        off, on = self.tmp / "output" / "off", self.tmp / "output" / "on"
        build(items, off, LongEar())
        ear = LongEar()
        build(items, on, ear, keep_unbroken_seconds=26.0)
        self.assertEqual(self.clip_files(on), sorted(self.clip_files(off) + ["a_0003.txt", "a_0003.wav"]))
        for n in self.clip_files(off):                                      # the other clips: the same names, the same bytes
            self.assertEqual((on / n).read_bytes(), (off / n).read_bytes(), n)
        data, _, _, _ = read_wav(on / "a_0003.wav")
        self.assertEqual(len(ear.heard), 3)
        self.assertEqual(ear.heard[2], hashlib.sha1(data.astype("<i2").tobytes()).hexdigest())
        man, before = self.manifest(on), self.manifest(off)
        by = {c["wav"]: c for c in man["clips"]}
        self.assertIs(by["a_0003.wav"]["unbroken"], True)
        self.assertLessEqual(by["a_0003.wav"]["seconds"], 26.0)
        self.assertEqual([c for c in man["clips"] if c["wav"] != "a_0003.wav"], before["clips"])
        for c in before["clips"]:
            self.assertNotIn("unbroken", c)
        self.assertEqual((man["format"], man["settings"]["keep_unbroken_seconds"]), (1, 26.0))
        r = man["recordings"][0]
        self.assertEqual((r["unbroken"], r["kept"], r["dropped"]), (1, 3, 1))
        self.assertEqual(r["kept"] + r["dropped"], r["formed"] + r["discarded"])

    def test_a_clip_kept_whole_passes_the_same_text_checks(self):
        items = [("a.wav", unbroken_between()[None], SR)]
        for answers, reason in (([], "text does not fit the clip length"),           # FakeEar's sentence is too short for 25 s
                                ([None, None, ("", None)], "no words heard"),
                                ([None, None, (" ".join(["word"] * 50), -2.0)], "unsure what is said")):
            out = self.tmp / "output" / reason.replace(" ", "_")
            ear = FakeEar(answers)
            res = build(items, out, ear, keep_unbroken_seconds=26.0)
            self.assertFalse((out / "a_0003.wav").exists(), reason)
            self.assertEqual([c["wav"] for c in res["clips"]], ["a_0001.wav", "a_0002.wav"], reason)
            tried = [d for d in self.manifest(out)["dropped"] if abs(d["start"] - 89200 / SR) < 1e-6 and abs(d["end"] - 491600 / SR) < 1e-6]
            self.assertEqual(len(tried), 1, reason)
            self.assertEqual((tried[0]["reason"], tried[0].get("unbroken")), (reason, True), reason)
            self.assertEqual(len(ear.heard), 3, reason)

    def test_the_report_marks_clips_kept_whole_and_those_tried(self):
        items = [("a.wav", unbroken_between()[None], SR)]
        report = build(items, self.tmp / "output" / "whole", LongEar(), keep_unbroken_seconds=26.0)["report"]
        self.assertIn("in 3 clips (1 kept whole)", report)
        self.assertIn("\n\nKept whole, no pause to cut at (first 1 of 1):\n", report)
        self.assertRegex(report, r"\n  a\.wav\s+a_0003\.wav\s+00:05\.6-00:30\.7\s+\(25\.1 s\)\n")
        self.assertLess(report.index("Kept whole, no pause"), report.index("Dropped ("))
        self.assertIn(LONG_CLIPS, report)
        tried = build(items, self.tmp / "output" / "tried", FakeEar(), keep_unbroken_seconds=26.0)["report"]
        self.assertRegex(tried, r"(?m)^  a\.wav\s+00:05\.6-00:30\.7  text does not fit the clip length \(25\.\d s\), "
                                r"tried whole: no pause to cut at, quietest moment 1 dB below the voice$")
        self.assertNotIn("Kept whole", tried)
        self.assertNotIn(LONG_CLIPS, tried)
        plain = build(items, self.tmp / "output" / "off", FakeEar())["report"]
        tones = build([("t.wav", three_tones()[None], SR)], self.tmp / "output" / "tones")["report"]
        for other in (plain, tones):                                        # the control: without the setting none of it
            for text in ("kept whole", "tried whole", LONG_CLIPS.lower()):
                self.assertNotIn(text, other.lower())

    def test_the_report_says_how_quiet_the_quietest_moment_is(self):
        dip = steady(0.2, level=0.3 * 10 ** (-28.7 / 20))
        x = cat(silence(0.5), steady(10), dip, steady(10), silence(1.5), speech(5, 330), silence(0.5))
        out = self.tmp / "output" / "dip"
        res = build([("dip.wav", x[None], SR)], out)
        self.assertRegex(res["report"], r"(?m)no pause to cut at \(20\.2 s\), quietest moment 28 dB below the voice$")   # 28.7: 28, not 29
        self.assertIn("\n\n" + HINT, res["report"])
        [stretch] = [d for d in self.manifest(out)["dropped"] if d["reason"] == "no pause to cut at"]
        self.assertAlmostEqual(stretch["quietest_db"], 28.7, delta=0.05)
        tones = build([("t.wav", three_tones()[None], SR)], self.tmp / "output" / "tones")["report"]
        self.assertNotIn("quietest moment", tones)
        self.assertNotIn(HINT, tones)
        short = build([("s.wav", cat(speech(4), silence(1.5), speech(1, 330), silence(1.5))[None], SR)], self.tmp / "output" / "short")["report"]
        self.assertIn("dropped 1: too short 1", short)                     # dropped, but not for want of a pause: no hint
        self.assertNotIn("quietest moment", short)
        self.assertNotIn(HINT, short)

    def test_a_clip_kept_whole_is_levelled_like_the_others(self):
        x = unbroken_between()
        [whole] = [c for c in cut(x, keep_unbroken_seconds=26.0)["candidates"] if c.get("unbroken")]
        start = int(round((0.5 + 5 + 0.15) * SR))                            # the 25 s of speech, measured apart from the node
        self.assertAlmostEqual(whole["rms_db"], 10 * math.log10(float((x[start:start + 25 * SR].double() ** 2).mean())), delta=0.05)
        out = self.tmp / "output" / "level"
        build([("a.wav", x[None], SR)], out, LongEar(), keep_unbroken_seconds=26.0)
        for name in ("a_0001.wav", "a_0002.wav", "a_0003.wav"):
            pcm = torch.from_numpy(read_wav(out / name)[0].astype(np.float64)) / 32767
            body = pcm[int(0.5 * SR):-int(0.5 * SR)]
            self.assertAlmostEqual(10 * math.log10(float((body ** 2).mean())), -20.0, delta=1.0, msg=name)

    def test_several_recordings_count_and_name_their_own_clips_kept_whole(self):
        two = cat(silence(0.5), speech(5), silence(0.15), speech(20, 330), silence(0.15), speech(5, 440), silence(0.15),
                  speech(22, 550), silence(0.15), speech(6), silence(0.5))       # two stretches without a pause
        for items, counts, names in (
                ([("one.wav", three_tones()[None], SR), ("two.wav", unbroken_between()[None], SR)], [0, 1], [("two.wav", "two_0003.wav")]),
                ([("one.wav", unbroken_between()[None], SR), ("two.wav", two[None], SR)], [1, 2],
                 [("one.wav", "one_0003.wav"), ("two.wav", "two_0004.wav"), ("two.wav", "two_0005.wav")])):
            out = self.tmp / "output" / "_".join(map(str, counts))
            res = build(items, out, LongEar(), keep_unbroken_seconds=26.0)
            man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
            self.assertEqual([r["unbroken"] for r in man["recordings"]], counts)
            self.assertEqual([(c["source"], c["wav"]) for c in man["clips"] if c.get("unbroken")], names)
            for (name, wav) in names:
                self.assertRegex(res["report"], rf"\n  {re.escape(name)}\s+{re.escape(wav)}\s+\d\d:\d\d\.\d-")
            for name, u in zip(("one.wav", "two.wav"), counts):
                [line] = [l for l in res["report"].splitlines() if l.startswith(f"  {name}  in ")]
                self.assertEqual(f"clips ({u} kept whole)" in line, u > 0, line)
                self.assertNotIn("kept whole)", line.replace(f"({u} kept whole)", ""), line)
            self.assertIn(f"Kept whole, no pause to cut at (first {sum(counts)} of {sum(counts)}):", res["report"])
        with patch.object(V, "DROPPED_SHOWN", 2):                                # the list of clips kept whole is cut off like the dropped one
            report = build(items, self.tmp / "output" / "capped", LongEar(), keep_unbroken_seconds=26.0)["report"]
        self.assertIn("Kept whole, no pause to cut at (first 2 of 3):\n", report)
        listed = report.split("Kept whole, no pause to cut at (first 2 of 3):\n")[1].split("\n\n")[0].splitlines()
        self.assertEqual(len(listed), 2)


class FolderTest(TempCase):
    def items(self):
        return [("a.wav", three_tones()[None], SR)]

    def snapshot(self, folder):
        return {n: sha1_of(Path(folder) / n) for n in sorted(os.listdir(folder)) if (Path(folder) / n).is_file()}

    def test_new_or_empty_folder_is_used(self):
        out = self.tmp / "output" / "deep" / "er" / "ds"
        self.assertEqual(len(build(self.items(), out)["clips"]), 3)
        empty = self.tmp / "output" / "empty"
        empty.mkdir()
        self.assertEqual(len(build(self.items(), empty)["clips"]), 3)
        self.assertEqual(V.folder_refusal(V.inspect_folder(str(self.tmp / "output" / "new")), "replace"), "")
        self.assertIn("must be one of", V.folder_refusal(V.inspect_folder(str(empty)), "overwrite"))

    def test_folder_with_someone_elses_files_is_refused_and_untouched(self):
        src = self.recordings()
        write_wav(src / "a.wav", three_tones(), SR)
        (src / "a.txt").write_text("my own notes")
        before = self.snapshot(src)
        for mode in ("replace", "replace even if edited"):
            with self.assertRaises(ValueError) as cm:
                build(self.items(), src, mode=mode)                        # the recordings folder as output
            self.assertIn("holds files this node did not write (a.txt, a.wav)", str(cm.exception))
            self.assertIn("Nothing was changed", str(cm.exception))
        self.assertEqual(self.snapshot(src), before)
        self.assertIn("did not write", V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=[str(src)], if_dataset_exists=["replace"],
                                                                         min_seconds=[3.0], max_seconds=[12.0]))
        other = self.tmp / "output" / "not_ours"                           # a list of clips that is not this node's
        other.mkdir()
        (other / "bfs_voice_dataset.json").write_text(json.dumps({"made_by": "someone", "format": 1, "clips": []}))
        (other / "precious.dat").write_text("x")
        with self.assertRaises(ValueError) as cm:
            build(self.items(), other)
        self.assertIn("did not write", str(cm.exception))
        self.assertEqual(sorted(os.listdir(other)), ["bfs_voice_dataset.json", "precious.dat"])
        for broken in ("{not json", json.dumps([1, 2]), json.dumps({"made_by": "BFS Voice Dataset", "format": 2, "clips": []}),
                       json.dumps({"made_by": "BFS Voice Dataset", "format": 1, "clips": "x"})):
            (other / "bfs_voice_dataset.json").write_text(broken)
            self.assertIsNone(V.read_manifest(str(other)), broken)
        afile = self.tmp / "output" / "plain.txt"
        afile.write_text("x")
        with self.assertRaises(ValueError) as cm:
            build(self.items(), afile)
        self.assertIn("is a file", str(cm.exception))

    def test_replace_removes_exactly_what_the_last_run_wrote(self):
        out = self.tmp / "output" / "ds"
        build([("old.wav", three_tones()[None], SR)], out)
        (out / "train.jsonl").write_text("{}\n")
        (out / "notes.md").write_text("keep me")
        res = build([("new.wav", cat(speech(5, 550), silence(0.5))[None], SR)], out)
        self.assertEqual(sorted(os.listdir(out)), ["bfs_voice_dataset.json", "bfs_voice_report.log", "new_0001.txt", "new_0001.wav",
                                                   "notes.md", "train.jsonl"])
        self.assertEqual(len(res["clips"]), 1)
        self.assertEqual((out / "notes.md").read_text(), "keep me")
        self.assertEqual(V.inspect_folder(str(out))["pairs"], ["new_0001"])

    def test_extra_wav_next_to_an_old_dataset_is_refused(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        write_wav(out / "someone_else.wav", speech(4), SR)
        (out / "someone_else.txt").write_text("another voice")
        before = self.snapshot(out)
        for mode in ("replace", "replace even if edited"):
            with self.assertRaises(ValueError) as cm:
                build(self.items(), out, mode=mode)
            self.assertIn("clips this node did not write (someone_else.txt, someone_else.wav)", str(cm.exception))
        self.assertEqual(self.snapshot(out), before)
        self.assertEqual(len(build([], out, mode="keep")["clips"]), 4)      # keep uses the folder as it is

    def test_replace_stops_after_a_hand_edit_or_a_deleted_clip_and_the_third_mode_goes_on(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        (out / "a_0002.txt").write_text("what I really said\n", encoding="utf-8")
        before = self.snapshot(out)
        with self.assertRaises(ValueError) as cm:
            build(self.items(), out)
        self.assertIn("texts edited: a_0002.txt", str(cm.exception))
        self.assertIn("replace even if edited", str(cm.exception))
        self.assertEqual(self.snapshot(out), before)
        os.remove(out / "a_0003.wav")
        with self.assertRaises(ValueError) as cm:
            build(self.items(), out)
        self.assertIn("files removed: a_0003.wav", str(cm.exception))
        self.assertIn("changed by hand", V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=[str(out)], if_dataset_exists=["replace"]))
        self.assertIs(V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=[str(out)], if_dataset_exists=["keep"]), True)
        res = build(self.items(), out, mode="replace even if edited")
        self.assertEqual(len(res["clips"]), 3)
        self.assertEqual((out / "a_0002.txt").read_text(encoding="utf-8"), "this clip holds a tone of 330 hertz\n")
        self.assertEqual(sorted(os.listdir(out)), ["a_0001.txt", "a_0001.wav", "a_0002.txt", "a_0002.wav", "a_0003.txt", "a_0003.wav",
                                                   "bfs_voice_dataset.json", "bfs_voice_report.log"])

    def test_keep_does_no_work_and_changes_nothing(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        (out / "a_0002.txt").write_text("what I really said\n", encoding="utf-8")
        os.remove(out / "a_0003.wav")
        os.remove(out / "a_0003.txt")
        before = self.snapshot(out)
        ear = FakeEar()
        res = build([], out, ear, mode="keep")
        self.assertEqual(ear.heard, [])
        self.assertEqual(self.snapshot(out), before)
        self.assertEqual([c["wav"] for c in res["clips"]], ["a_0001.wav", "a_0002.wav"])
        self.assertIn("kept as it is: 2 clips", res["report"])
        self.assertIn("1 texts edited, 0 clips with edited audio, 1 clips removed since this node wrote them.", res["report"])
        self.assertEqual(tone_of(res["preview"][0][: 3 * SR].numpy(), SR), 220)
        with patch.object(V, "_make_transcriber", side_effect=AssertionError("model loaded")):
            node = V.BFSVoiceDataset().build([str(out)], ["keep"], ["en"], ["m"], [3.0], [12.0], [35.0])
        self.assertEqual((node["result"][0], node["result"][3]), (os.path.abspath(out), 2))
        self.assertEqual(self.snapshot(out), before)
        for where in (self.tmp / "output" / "nothing_here", self.tmp / "input"):
            with self.assertRaises(ValueError) as cm:
                build([], where, mode="keep")
            self.assertIn("nothing to keep", str(cm.exception))
        plain = self.tmp / "output" / "by_hand"                             # a folder made by hand works with keep
        plain.mkdir()
        write_wav(plain / "x.wav", speech(4), SR)
        (plain / "x.txt").write_text("hello there")
        write_wav(plain / "no_text.wav", speech(4), SR)
        write_wav(plain / "empty_text.wav", speech(4), SR)
        (plain / "empty_text.txt").write_text("  \n")
        self.assertEqual([c["wav"] for c in build([], plain, mode="keep")["clips"]], ["x.wav"])
        write_wav(plain / "LOUD.WAV", speech(4), SR)                        # the ending counts in any case
        (plain / "LOUD.txt").write_text("shouting")
        self.assertEqual([c["wav"] for c in build([], plain, mode="keep")["clips"]], ["LOUD.wav", "x.wav"])

    def test_failed_run_leaves_the_old_dataset_whole_and_cleans_up_next_time(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        before = self.snapshot(out)
        with self.assertRaises(RuntimeError):
            build(self.items(), out, FakeEar([None, None, RuntimeError("out of memory")]))
        self.assertEqual(self.snapshot(out), before)
        self.assertEqual([n for n in os.listdir(out) if n.startswith(".bfs_voice_building_")], [])
        left = out / ".bfs_voice_building_deadbeef"                        # what a killed run leaves behind
        left.mkdir()
        (left / "a_0001.wav").write_bytes(b"half")
        self.assertEqual(V.folder_refusal(V.inspect_folder(str(out)), "replace"), "")
        res = build([("b.wav", cat(speech(5, 550), silence(0.5))[None], SR)], out)
        self.assertEqual(len(res["clips"]), 1)
        self.assertFalse(left.exists())
        fresh = self.tmp / "output" / "fresh"                               # also when there was no dataset before
        (fresh / ".bfs_voice_building_00000000").mkdir(parents=True)
        self.assertEqual(len(build(self.items(), fresh)["clips"]), 3)
        self.assertEqual([n for n in os.listdir(fresh) if n.startswith(".")], [])

    def test_manifest_cannot_point_outside_the_folder(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        victim = self.tmp / "output" / "victim.wav"
        write_wav(victim, speech(1), SR)
        (self.tmp / "output" / "victim.txt").write_text("precious")
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        man["clips"].append({"wav": "../victim.wav", "txt": "../victim.txt", "text_sha1": "x"})
        man["clips"].append({"wav": str(victim), "txt": str(self.tmp / "output" / "victim.txt"), "text_sha1": "x"})
        (out / "bfs_voice_dataset.json").write_text(json.dumps(man), encoding="utf-8")
        build(self.items(), out, mode="replace even if edited")
        self.assertTrue(victim.exists())
        self.assertEqual((self.tmp / "output" / "victim.txt").read_text(), "precious")
        building = out / ".bfs_voice_building_cafe0003"
        building.mkdir()
        V.swap_dataset(str(out), str(building), ["../victim.wav", "../victim.txt", str(victim), "..", "", None, "sub/a.wav"], [])
        self.assertTrue(victim.exists())
        self.assertEqual((self.tmp / "output" / "victim.txt").read_text(), "precious")
        for name, ok in (("a.wav", True), ("../a.wav", False), ("a/b.wav", False), ("a\\b.wav", False), ("C:a.wav", False), ("..", False), ("", False)):
            self.assertEqual(V.bare_name(name), ok, name)

    def test_is_changed_moves_only_in_keep_mode(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        args = dict(output_folder=["ds"])
        self.assertEqual(V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["replace"], **args), "")
        kept = V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["keep"], **args)
        self.assertEqual(kept, V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["keep"], **args))
        (out / "train.jsonl").write_text("{}")                             # Dataset Maker's own file: no change
        self.assertEqual(kept, V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["keep"], **args))
        (out / "a_0001.txt").write_text("a longer text than before\n")
        edited = V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["keep"], **args)
        self.assertNotEqual(kept, edited)
        os.remove(out / "a_0002.wav")
        self.assertNotEqual(edited, V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["keep"], **args))
        self.assertEqual(V.BFSVoiceDataset.IS_CHANGED(if_dataset_exists=["replace even if edited"], **args), "")

    # ---- the planner's addendum: audio edits, what a list may name, the reversible swap

    def tree(self, folder):
        """Every file under the folder (dot-folders too) -> its hash, and every folder."""
        out = {}
        for base, dirs, files in os.walk(folder):
            rel = os.path.relpath(base, folder)
            out[rel + os.sep] = "folder"
            for f in files:
                out[os.path.join(rel, f)] = sha1_of(os.path.join(base, f))
        return out

    def new_items(self):
        return [("b.wav", cat(speech(5, 550), silence(1.5), speech(4, 660), silence(0.5))[None], SR)]

    def untouched(self, folder):
        st = V.inspect_folder(str(folder))
        return (st["edited"], st["edited_audio"], st["missing"], st["extra"], st["held"]) == ([], [], [], [], [])

    def fail_replace(self, when):
        """os.replace that raises PermissionError for the calls `when(index, source, target)` says; counts all calls."""
        real, calls = os.replace, []

        def replace(src, dst):
            calls.append((src, dst))
            if when(len(calls) - 1, str(src), str(dst)):
                raise PermissionError(13, "The process cannot access the file because it is being used by another process")
            return real(src, dst)

        return patch.object(os, "replace", replace), calls

    def test_the_list_stores_a_hash_of_every_wav_and_txt(self):
        out = self.tmp / "output" / "ds"
        res = build(self.items(), out)
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(man["format"], 1)
        for c in man["clips"]:
            self.assertEqual(c["wav_sha1"], sha1_of(out / c["wav"]))
            self.assertEqual(c["text_sha1"], sha1_of(out / c["txt"]))
        self.assertEqual(len({c["wav_sha1"] for c in man["clips"]}), 3)
        self.assertEqual(res["clips"], man["clips"])
        st = V.inspect_folder(str(out))
        self.assertEqual((st["edited"], st["edited_audio"], st["missing"], st["extra"]), ([], [], [], []))
        self.assertEqual(st["listed"], ["a_0001.wav", "a_0001.txt", "a_0002.wav", "a_0002.txt", "a_0003.wav", "a_0003.txt"])

    def test_replace_stops_after_a_clips_audio_was_edited(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        data = bytearray((out / "a_0002.wav").read_bytes())
        data[-2] ^= 0x01                                                    # a trimmed cough: here, one sample, same length
        (out / "a_0002.wav").write_bytes(bytes(data))
        before = self.tree(out)
        st = V.inspect_folder(str(out))
        self.assertEqual((st["edited_audio"], st["edited"], st["missing"]), (["a_0002.wav"], [], []))
        with self.assertRaises(ValueError) as cm:
            build(self.new_items(), out)
        self.assertIn("changed by hand (audio edited: a_0002.wav). Choose keep", str(cm.exception))
        self.assertEqual(self.tree(out), before)
        self.assertIn("audio edited: a_0002.wav", V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=[str(out)], if_dataset_exists=["replace"]))
        kept = build([], out, mode="keep")
        self.assertIn("0 texts edited, 1 clips with edited audio, 0 clips removed since this node wrote them.", kept["report"])
        self.assertEqual(self.tree(out), before)
        (out / "a_0001.txt").write_text("edited too\n", encoding="utf-8")
        os.remove(out / "a_0003.txt")
        with self.assertRaises(ValueError) as cm:
            build(self.new_items(), out)
        self.assertIn("(texts edited: a_0001.txt; audio edited: a_0002.wav; files removed: a_0003.txt)", str(cm.exception))
        self.assertEqual(len(build(self.new_items(), out, mode="replace even if edited")["clips"]), 2)
        self.assertEqual(sorted(n for n in os.listdir(out) if n.endswith((".wav", ".txt"))),
                         ["b_0001.txt", "b_0001.wav", "b_0002.txt", "b_0002.wav"])
        self.assertTrue(self.untouched(out))

    def test_a_list_without_hashes_counts_as_edited(self):
        for key, said in (("wav_sha1", "audio edited: a_0001.wav, a_0002.wav, a_0003.wav"), ("text_sha1", "texts edited: a_0001.txt, a_0002.txt, a_0003.txt")):
            out = self.tmp / "output" / key
            build(self.items(), out)
            man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
            for c in man["clips"]:
                del c[key]
            (out / "bfs_voice_dataset.json").write_text(json.dumps(man), encoding="utf-8")
            before = self.tree(out)
            with self.assertRaises(ValueError) as cm:
                build(self.new_items(), out)
            self.assertIn(said, str(cm.exception))
            self.assertEqual(len(build([], out, mode="keep")["clips"]), 3)
            self.assertEqual(self.tree(out), before)
            self.assertEqual(len(build(self.new_items(), out, mode="replace even if edited")["clips"]), 2)
            self.assertFalse((out / "a_0001.wav").exists())

    def test_a_list_can_only_name_wav_and_txt_clips(self):
        for name, ok in (("a.wav", True), ("A.WAV", True), ("b.txt", True), ("bfs_voice_dataset.json", True), ("bfs_voice_report.log", True),
                         ("thesis.docx", False), ("notes.md", False), ("train.jsonl", False), ("a.wav ", False), ("a.txt.", False),
                         ("../a.wav", False), ("sub/a.wav", False), ("", False), (None, False), ("other.json", False)):
            self.assertEqual(V.may_take(name), ok, repr(name))
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        precious = {"notes.md": "keep me", "train.jsonl": "{}", "thesis.docx": "years of work", "photo.jpg": "a face"}
        for name, text in precious.items():
            (out / name).write_text(text)
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        sha = lambda n: sha1_of(out / n)
        man["clips"] += [{"wav": "notes.md", "txt": "train.jsonl", "wav_sha1": sha("notes.md"), "text_sha1": sha("train.jsonl")},
                         {"wav": "thesis.docx", "txt": "photo.jpg", "wav_sha1": sha("thesis.docx"), "text_sha1": sha("photo.jpg")},
                         {"wav": "a_0001.wav", "txt": "thesis.docx", "wav_sha1": sha("a_0001.wav"), "text_sha1": sha("thesis.docx")}]
        (out / "bfs_voice_dataset.json").write_text(json.dumps(man), encoding="utf-8")
        self.assertEqual(len(V.inspect_folder(str(out))["listed"]), 6)       # the three real clips; the other entries count for nothing
        for mode in ("replace", "replace even if edited"):
            build(self.new_items(), out, mode=mode)
            self.assertEqual({n: (out / n).read_text() for n in precious}, precious, mode)
            self.assertFalse((out / "a_0001.wav").exists())
        # an entry with its fields the wrong way round names no clip: its files are somebody else's
        (out / "x.txt").write_text("hello")
        write_wav(out / "y.wav", speech(4), SR)
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        man["clips"].append({"wav": "x.txt", "txt": "y.wav", "wav_sha1": sha("x.txt"), "text_sha1": sha("y.wav")})
        (out / "bfs_voice_dataset.json").write_text(json.dumps(man), encoding="utf-8")
        st = V.inspect_folder(str(out))
        self.assertEqual(st["extra"], ["x.txt", "y.wav"])
        for mode in ("replace", "replace even if edited"):
            with self.assertRaises(ValueError) as cm:
                build(self.new_items(), out, mode=mode)
            self.assertIn("clips this node did not write (x.txt, y.wav)", str(cm.exception))
        # the swap itself takes nothing that is not a clip, whoever asks
        os.remove(out / "x.txt")
        os.remove(out / "y.wav")
        victim = self.tmp / "output" / "victim.wav"
        write_wav(victim, speech(1), SR)
        building = out / ".bfs_voice_building_cafe0001"
        building.mkdir()
        (building / "n_0001.wav").write_bytes(b"new")
        V.swap_dataset(str(out), str(building), ["notes.md", "../victim.wav", str(victim), "thesis.docx", "b_0001.wav", "..", "", None], ["n_0001.wav"])
        self.assertEqual({n: (out / n).read_text() for n in precious}, precious)
        self.assertTrue(victim.exists())
        self.assertFalse((out / "b_0001.wav").exists())
        self.assertEqual((out / "n_0001.wav").read_bytes(), b"new")
        self.assertEqual([n for n in os.listdir(out) if n.startswith(".bfs_voice_old_")], [])

    def test_name_case_follows_the_file_system(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        for c in man["clips"]:                                              # as if the list said A_0001.wav for the file a_0001.wav
            c["wav"] = c["wav"].upper().replace(".WAV", ".wav")
        (out / "bfs_voice_dataset.json").write_text(json.dumps(man), encoding="utf-8")
        with patch.object(V, "name_key", lambda n: n), patch.object(V.os.path, "isfile", lambda p: os.path.basename(p) in os.listdir(os.path.dirname(p)) and os.path.exists(p)):
            st = V.inspect_folder(str(out))                                 # Linux: another name, so the file is not the listed one
            self.assertEqual(st["extra"], ["a_0001.wav", "a_0002.wav", "a_0003.wav"])
            self.assertEqual(st["missing"], ["A_0001.wav", "A_0002.wav", "A_0003.wav"])
            for mode in ("replace", "replace even if edited"):
                self.assertIn("clips this node did not write", V.folder_refusal(st, mode))
        with patch.object(V, "name_key", str.lower):                        # Windows: the same file
            st = V.inspect_folder(str(out))
            self.assertEqual(st["extra"], [])
        self.assertEqual(V.name_key("Abc.WAV"), os.path.normcase("Abc.WAV"))
        write_wav(out / "SONG.WAV", speech(4), SR)                          # a clip of somebody else, whatever the case of its ending
        (out / "SONG.TXT").write_text("la la")
        fresh = self.tmp / "output" / "fresh"
        build(self.items(), fresh)
        write_wav(fresh / "SONG.WAV", speech(4), SR)
        self.assertEqual(V.inspect_folder(str(fresh))["extra"], ["SONG.WAV"])
        self.assertIn("clips this node did not write (SONG.WAV)", V.folder_refusal(V.inspect_folder(str(fresh)), "replace"))

    def test_a_failure_at_any_step_of_the_swap_changes_nothing(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        (out / "train.jsonl").write_text("{}")
        before = self.tree(out)
        counting, calls = self.fail_replace(lambda i, s, d: False)
        probe = self.tmp / "output" / "probe"
        shutil.copytree(out, probe)
        with counting:
            build(self.new_items(), probe)
        moves = len(calls)
        self.assertEqual(moves, 8 + 6)                                      # out: list, report, 3 clips; in: 2 clips, report, list
        self.assertEqual([os.path.basename(s) for s, _d in calls[:2]], ["bfs_voice_dataset.json", "bfs_voice_report.log"])
        self.assertEqual(os.path.basename(calls[-1][0]), "bfs_voice_dataset.json")      # the list goes in last
        for k in range(moves):
            failing, seen = self.fail_replace(lambda i, s, d, k=k: i == k)
            with failing:
                with self.assertRaises(RuntimeError) as cm:
                    build(self.new_items(), out)
            self.assertIn("could not be replaced (", str(cm.exception), k)
            self.assertIn("Nothing was changed.", str(cm.exception), k)
            self.assertIn(os.path.basename(seen[k][0]) + ":", str(cm.exception), k)
            self.assertEqual(self.tree(out), before, f"after a failure at move {k}")
            self.assertTrue(self.untouched(out), k)
        self.assertEqual(len(build(self.new_items(), out)["clips"]), 2)     # and then it simply works
        self.assertEqual(sorted(os.listdir(out)), ["b_0001.txt", "b_0001.wav", "b_0002.txt", "b_0002.wav", "bfs_voice_dataset.json",
                                                   "bfs_voice_report.log", "train.jsonl"])
        self.assertTrue(self.untouched(out))

    @unittest.skipUnless(os.name == "nt", "only Windows refuses to move a file another program holds open")
    def test_an_old_clip_open_in_another_program_changes_nothing(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        before = self.tree(out)
        with open(out / "a_0002.wav", "rb"):                                # as a player would hold it
            with self.assertRaises(RuntimeError) as cm:
                build(self.new_items(), out)
        self.assertIn("could not be replaced (a_0002.wav:", str(cm.exception))
        self.assertIn("If a clip is open in another program, close it and queue again. Nothing was changed.", str(cm.exception))
        self.assertEqual(self.tree(out), before)
        self.assertTrue(self.untouched(out))
        self.assertEqual(len(build(self.new_items(), out)["clips"]), 2)

    def test_a_full_disk_while_writing_the_list_changes_nothing(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        before = self.tree(out)
        with patch.object(V.json, "dump", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                build(self.new_items(), out)
        self.assertEqual(self.tree(out), before)
        self.assertTrue(self.untouched(out))

    def test_when_putting_back_fails_the_old_clips_stay_and_the_message_says_where(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        old = {n: sha1_of(out / n) for n in os.listdir(out)}
        state = {"failed_in": False}

        def when(i, src, dst):
            moving_in = ".bfs_voice_building_" in src and ".bfs_voice_building_" not in dst
            if moving_in and not state["failed_in"]:
                state["failed_in"] = True
                return True
            return ".bfs_voice_old_" in src and os.path.basename(src) == "a_0001.wav"   # putting this one back fails too

        failing, _calls = self.fail_replace(when)
        with failing:
            with self.assertRaises(RuntimeError) as cm:
                build(self.new_items(), out)
        said = str(cm.exception)
        held = [n for n in os.listdir(out) if n.startswith(".bfs_voice_old_")]
        self.assertEqual(len(held), 1)
        self.assertIn("1 old files could not be put back (a_0001.wav)", said)
        self.assertIn(f"They are in '{out / held[0]}'", said)
        self.assertIn("The new clips were not kept.", said)
        self.assertEqual(os.listdir(out / held[0]), ["a_0001.wav"])
        self.assertEqual(sha1_of(out / held[0] / "a_0001.wav"), old["a_0001.wav"])      # nothing of the old dataset is lost
        for n in old:
            if n != "a_0001.wav":
                self.assertEqual(sha1_of(out / n), old[n], n)
        self.assertEqual([n for n in os.listdir(out) if n.startswith(".bfs_voice_building_") or n.startswith("b_")], [])
        before = self.tree(out)
        for mode in ("replace", "keep", "replace even if edited"):
            with self.assertRaises(ValueError) as cm:
                build(self.new_items(), out, mode=mode)
            self.assertIn("holds clips an earlier run was replacing (a_0001.wav). Move them back", str(cm.exception), mode)
            self.assertIn(held[0], V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=[str(out)], if_dataset_exists=[mode]))
        self.assertEqual(self.tree(out), before)
        os.replace(out / held[0] / "a_0001.wav", out / "a_0001.wav")        # the user moves it back and deletes the folder
        os.rmdir(out / held[0])
        self.assertTrue(self.untouched(out))
        self.assertEqual({n: sha1_of(out / n) for n in os.listdir(out)}, old)

    def test_old_clips_left_by_a_killed_run_are_never_deleted(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        for folder in (out, self.tmp / "output" / "bare"):
            (folder / ".bfs_voice_old_deadbeef").mkdir(parents=True)
            (folder / ".bfs_voice_old_deadbeef" / "a_0001.wav").write_bytes(b"the only copy")
            (folder / ".bfs_voice_building_deadbeef").mkdir()
            (folder / ".bfs_voice_building_deadbeef" / "half.wav").write_bytes(b"half")
            before = self.tree(folder)
            for mode in ("replace", "keep", "replace even if edited"):
                with self.assertRaises(ValueError) as cm:
                    build(self.new_items(), folder, mode=mode)
                self.assertIn("holds clips an earlier run was replacing (a_0001.wav)", str(cm.exception), mode)
                self.assertEqual(self.tree(folder), before, mode)           # the building folder beside it stays too
        empty = self.tmp / "output" / "empty_one"
        build(self.items(), empty)
        (empty / ".bfs_voice_old_00000000").mkdir()                         # an empty one is nobody's clips
        self.assertEqual(V.folder_refusal(V.inspect_folder(str(empty)), "replace"), "")
        build(self.new_items(), empty)
        self.assertEqual([n for n in os.listdir(empty) if n.startswith(".")], [])

    def test_the_swap_never_overwrites_a_file_that_is_in_the_way(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        before = self.tree(out)
        building = out / ".bfs_voice_building_cafe0002"
        building.mkdir()
        (building / "n_0001.wav").write_bytes(b"new one")
        (building / "train.jsonl").write_bytes(b"new")
        (out / "train.jsonl").write_text("the trainer's own")
        before = self.tree(out)
        with self.assertRaises(RuntimeError) as cm:
            V.swap_dataset(str(out), str(building), ["bfs_voice_dataset.json", "a_0001.wav", "a_0001.txt"], ["n_0001.wav", "train.jsonl"])
        self.assertIn("could not be replaced (train.jsonl: a file of that name is in the way)", str(cm.exception))
        self.assertEqual(self.tree(out), before)                            # the new file went back, the old ones too
        self.assertEqual((out / "train.jsonl").read_text(), "the trainer's own")

    def test_clips_edited_while_the_run_was_working_are_not_replaced(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)

        class Editing(FakeEar):
            def __call__(self, wave_, sr):
                if not self.heard:                                          # the user fixes a text while the new run transcribes
                    (out / "a_0002.txt").write_text("what I really said\n", encoding="utf-8")
                return super().__call__(wave_, sr)

        with self.assertRaises(ValueError) as cm:
            build(self.new_items(), out, Editing())
        self.assertIn("texts edited: a_0002.txt", str(cm.exception))
        self.assertEqual((out / "a_0002.txt").read_text(encoding="utf-8"), "what I really said\n")
        self.assertEqual(sorted(n for n in os.listdir(out) if n.endswith(".wav")), ["a_0001.wav", "a_0002.wav", "a_0003.wav"])
        self.assertEqual([n for n in os.listdir(out) if n.startswith(".")], [])

    def test_old_clips_that_cannot_be_deleted_after_the_swap_are_reported(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        real = shutil.rmtree

        def rmtree(path, *a, **k):
            if os.path.basename(str(path)).startswith(".bfs_voice_old_"):
                return None                                                 # as if a virus scanner held on to them
            return real(path, *a, **k)

        with patch.object(shutil, "rmtree", rmtree):
            res = build(self.new_items(), out)
        self.assertEqual(len(res["clips"]), 2)                              # the run itself went through
        held = [n for n in os.listdir(out) if n.startswith(".bfs_voice_old_")]
        self.assertEqual(len(held), 1)
        self.assertTrue(res["report"].endswith(f"Warning: the old clips could not be deleted and are in '{out / held[0]}'. Delete that "
                                               f"folder; until then this node refuses the output folder."))
        self.assertEqual(sorted(n for n in os.listdir(out) if n.endswith(".wav")), ["b_0001.wav", "b_0002.wav"])
        self.assertIn("holds clips an earlier run was replacing", V.folder_refusal(V.inspect_folder(str(out)), "keep"))
        real(out / held[0])
        self.assertTrue(self.untouched(out))

    def test_a_listed_name_that_is_a_link_is_moved_as_a_link(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        victim = self.tmp / "output" / "outside.wav"
        write_wav(victim, speech(2), SR)
        kept = sha1_of(victim)
        os.remove(out / "a_0001.wav")
        try:
            os.symlink(victim, out / "a_0001.wav")
        except (OSError, NotImplementedError) as e:
            self.skipTest(f"cannot make a link here (on Windows this needs Developer Mode): {e!r}")
        build(self.new_items(), out, mode="replace even if edited")
        self.assertEqual(sha1_of(victim), kept)                             # the link went, not what it points at
        self.assertFalse(os.path.lexists(out / "a_0001.wav"))

    def test_a_list_that_names_a_clip_twice_is_replaced_like_any_other(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        man = json.loads((out / "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        man["clips"] += [dict(man["clips"][0]), dict(man["clips"][0])]
        (out / "bfs_voice_dataset.json").write_text(json.dumps(man), encoding="utf-8")
        st = V.inspect_folder(str(out))
        self.assertEqual((st["listed"].count("a_0001.wav"), st["edited"], st["edited_audio"], st["missing"]), (3, [], [], []))
        self.assertEqual(len(build(self.new_items(), out)["clips"]), 2)     # each file is set aside once
        self.assertEqual(sorted(n for n in os.listdir(out) if n.endswith(".wav")), ["b_0001.wav", "b_0002.wav"])
        self.assertTrue(self.untouched(out))

    def test_clips_named_with_capitals_are_this_nodes_own(self):
        out = self.tmp / "output" / "ds"
        for _ in range(2):                                                  # the second run replaces the first: nothing is foreign
            res = build([("My Voice.wav", three_tones()[None], SR)], out)
            self.assertEqual([c["wav"] for c in res["clips"]], ["My_Voice_0001.wav", "My_Voice_0002.wav", "My_Voice_0003.wav"])
        self.assertTrue(self.untouched(out))

    def test_a_folder_named_like_a_listed_clip_is_left_where_it_is(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        os.remove(out / "a_0001.wav")
        (out / "a_0001.wav").mkdir()                                        # somebody's folder, whatever its name
        (out / "a_0001.wav" / "inside.dat").write_text("mine")
        self.assertEqual(V.inspect_folder(str(out))["missing"], ["a_0001.wav"])
        build(self.new_items(), out, mode="replace even if edited")
        self.assertEqual((out / "a_0001.wav" / "inside.dat").read_text(), "mine")
        self.assertFalse((out / "a_0001.txt").exists())
        self.assertEqual([n for n in os.listdir(out) if n.startswith(".")], [])

    def test_a_run_that_keeps_no_clip_leaves_the_old_dataset_whole(self):
        out = self.tmp / "output" / "ds"
        build(self.items(), out)
        before = self.tree(out)
        for mode in ("replace", "replace even if edited"):
            with self.assertRaises(ValueError) as cm:
                build([("quiet.wav", silence(8)[None], SR)], out, mode=mode)
            self.assertIn("no clip could be made", str(cm.exception))
            with self.assertRaises(ValueError):
                build(self.new_items(), out, FakeEar([("", None), ("", None)]), mode=mode)
            self.assertEqual(self.tree(out), before, mode)

    def test_build_dataset_enforces_the_limits_at_run_time(self):
        out = self.tmp / "output" / "limits"
        ear = FakeEar()
        for settings, said in ((dict(max_seconds=35.0), "max_seconds is 35.0; it must be between 4 and 30"),
                               (dict(min_seconds=0.5), "min_seconds is 0.5; it must be between 1 and 15"),
                               (dict(silence_db=5.0), "silence_db is 5.0; it must be between 20 and 60"),
                               (dict(max_seconds=float("nan")), "max_seconds is nan"),
                               (dict(mode="overwrite"), "if_dataset_exists is 'overwrite'"),
                               (dict(min_seconds=5.0, max_seconds=6.0), "at least 2 more")):
            with self.assertRaises(ValueError) as cm:
                build(self.items(), out, ear, **settings)
            self.assertIn(said, str(cm.exception))
        self.assertFalse(out.exists())
        self.assertEqual(ear.heard, [])
        with self.assertRaises(ValueError) as cm:                           # the same through the node, as ComfyUI calls it
            V.BFSVoiceDataset().build([str(out)], ["replace"], ["en"], ["m"], [3.0], [35.0], [35.0],
                                      audio=[{"waveform": three_tones()[None, None], "sample_rate": SR}])
        self.assertIn("max_seconds is 35.0", str(cm.exception))
        self.assertFalse(out.exists())
        with self.assertRaises(ValueError):                                 # also with keep: the settings are wrong all the same
            build([], out, mode="keep", max_seconds=35.0)

    def test_keep_unbroken_seconds_is_checked_at_run_time(self):
        out = self.tmp / "output" / "unbroken"
        ear = FakeEar()
        cross = "BFS Voice Dataset: keep_unbroken_seconds ({}) must be 0 (off) or more than max_seconds ({})."
        outside = "BFS Voice Dataset: keep_unbroken_seconds is {}; it must be between 0 and 30."
        for value, said in ((10.0, cross.format(10, 12)), (12.0, cross.format(12, 12)), (30.5, outside.format("30.5")),
                            (-1.0, outside.format("-1.0")), (float("nan"), outside.format("nan")), (True, outside.format("True")),
                            ("20", outside.format("'20'"))):
            for mode in ("replace", "keep"):
                with self.assertRaises(ValueError) as cm:
                    build(self.items() if mode == "replace" else [], out, ear, mode=mode, keep_unbroken_seconds=value)
                self.assertEqual(str(cm.exception), said, (value, mode))
        self.assertFalse(out.exists())
        self.assertEqual(ear.heard, [])
        with patch.object(V, "_make_transcriber", lambda model, language: ear):    # a linked value: checked before any work
            with self.assertRaises(ValueError) as cm:
                V.BFSVoiceDataset().build([str(out)], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0],
                                          audio=[{"waveform": three_tones()[None, None], "sample_rate": SR}], keep_unbroken_seconds=[10.0])
        self.assertEqual(str(cm.exception), cross.format(10, 12))
        self.assertFalse(out.exists())
        self.assertEqual(ear.heard, [])
        for value in (0, 0.0, 12.5, 30.0):
            self.assertEqual(V.settings_problem("replace", 3.0, 12.0, 35.0, value), "", value)
        self.assertEqual(V.settings_problem("replace", 3.0, 30.0, 35.0, 30.0), cross.format(30, 30))


class NodeTest(TempCase):
    def test_inputs_are_named_and_ordered_as_documented(self):
        files, ds = V.BFSVoiceFiles.INPUT_TYPES(), V.BFSVoiceDataset.INPUT_TYPES()
        self.assertEqual(list(files["required"]), ["folder", "max_total_minutes"])
        self.assertEqual(list(ds["required"]), ["output_folder", "if_dataset_exists", "language", "whisper_model", "min_seconds",
                                                "max_seconds", "silence_db"])
        self.assertEqual(list(ds["optional"]), ["audio", "names", "keep_unbroken_seconds"])
        self.assertEqual(ds["required"]["if_dataset_exists"][0], ["replace", "keep", "replace even if edited"])
        self.assertTrue(ds["optional"]["names"][1]["forceInput"])
        self.assertEqual([ds["required"][k][1]["default"] for k in ds["required"]],
                         ["voice_dataset/my_voice", "replace", "en", "openai/whisper-large-v3-turbo", 3.0, 12.0, 35.0])
        self.assertEqual((V.BFSVoiceFiles.RETURN_TYPES, V.BFSVoiceFiles.OUTPUT_IS_LIST), (("AUDIO", "STRING"), (True, True)))
        self.assertEqual(V.BFSVoiceDataset.RETURN_TYPES, ("STRING", "STRING", "AUDIO", "INT"))
        self.assertEqual(V.BFSVoiceDataset.RETURN_NAMES, ("dataset_folder", "report", "preview", "clips"))
        self.assertTrue(V.BFSVoiceDataset.INPUT_IS_LIST and V.BFSVoiceDataset.OUTPUT_NODE)
        self.assertEqual((V.BFSVoiceFiles.CATEGORY, V.BFSVoiceDataset.CATEGORY), ("BFS/voice", "BFS/voice"))
        self.assertNotIn("seed", list(ds["required"]) + list(files["required"]))
        import inspect                                # a **kwargs here would switch off ComfyUI's own min/max checks
        for cls in (V.BFSVoiceFiles, V.BFSVoiceDataset):
            self.assertIsNone(inspect.getfullargspec(cls.VALIDATE_INPUTS).varkw, cls.__name__)
        self.assertEqual(inspect.getfullargspec(V.BFSVoiceFiles.VALIDATE_INPUTS).args, ["cls", "folder"])
        self.assertEqual(inspect.getfullargspec(V.BFSVoiceDataset.VALIDATE_INPUTS).args,
                         ["cls", "output_folder", "if_dataset_exists", "min_seconds", "max_seconds", "keep_unbroken_seconds"])
        self.assertEqual(V.NODE_DISPLAY_NAME_MAPPINGS, {"BFSVoiceFiles": "BFS Voice Files", "BFSVoiceDataset": "BFS Voice Dataset"})
        for cls in (V.BFSVoiceFiles, V.BFSVoiceDataset):
            for group in cls.INPUT_TYPES().values():
                for name, spec in group.items():
                    self.assertTrue(spec[1].get("tooltip"), name)

    def test_one_item_lists_are_unwrapped(self):
        made = []
        mono = {"waveform": three_tones()[None, None], "sample_rate": SR}
        pair = {"waveform": torch.stack([cat(speech(5, 550), silence(0.5)), cat(speech(5, 660), silence(0.5))])[:, None], "sample_rate": SR}

        def make(model, language):
            made.append((model, language))
            return FakeEar()

        with patch.object(V, "_make_transcriber", make):
            out = V.BFSVoiceDataset().build(["my set"], ["replace"], [" en "], ["some/model"], [3.0], [12.0], [35.0], audio=[mono, pair])
        folder, report, preview, clips = out["result"]
        self.assertEqual(folder, os.path.abspath(self.tmp / "output" / "my set"))
        self.assertEqual(clips, 5)
        self.assertEqual(out["ui"]["text"], [report])
        self.assertEqual((tuple(preview["waveform"].shape[:2]), preview["sample_rate"]), ((1, 1), SR))
        self.assertEqual(made, [("some/model", "en")])                     # one model for the whole run
        self.assertEqual(sorted(n for n in os.listdir(folder) if n.endswith(".wav")),
                         ["audio_01_0001.wav", "audio_01_0002.wav", "audio_01_0003.wav", "audio_02_0001.wav", "audio_02_2_0001.wav"])
        self.assertIn("Model: some/model", report)
        man = json.loads(Path(folder, "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual([r["name"] for r in man["recordings"]], ["audio_01", "audio_02", "audio_02_2"])    # each item of a batch has its own
        self.assertIn("at least 2 more", V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=["x"], if_dataset_exists=["replace"],
                                                                         min_seconds=[5.0], max_seconds=[6.0]))
        self.assertIs(V.BFSVoiceDataset.VALIDATE_INPUTS(), True)
        # ComfyUI hands a linked input over as the tuple (None,): nothing to check before the run, nothing to refuse
        self.assertIs(V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=(None,), if_dataset_exists=["replace"]), True)
        self.assertIs(V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=(None,), if_dataset_exists=["keep"]), True)
        self.assertIs(V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=["x"], if_dataset_exists=(None,), min_seconds=(None,), max_seconds=[12.0]), True)
        self.assertIs(V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=["x"], if_dataset_exists=["replace"], min_seconds=[3.0], max_seconds=(None,)), True)
        self.assertEqual((V.one((None,)), V.one([None]), V.one(["a"]), V.one("a"), V.one([]), V.one(None)), (None, None, "a", "a", [], None))
        self.assertEqual(V.BFSVoiceDataset.VALIDATE_INPUTS(output_folder=["  "], if_dataset_exists=["replace"]), "BFS Voice Dataset: output_folder is empty.")
        self.assertEqual(V.BFSVoiceDataset.IS_CHANGED(output_folder=(None,), if_dataset_exists=["replace"], audio=(None,)), "")

    def test_a_linked_input_arrives_as_a_tuple_of_none_and_is_never_refused(self):
        hook = V.BFSVoiceDataset.VALIDATE_INPUTS
        full = dict(output_folder=["x"], if_dataset_exists=["replace"], min_seconds=[3.0], max_seconds=[12.0])
        self.assertIs(hook(**full), True)
        for name in full:
            self.assertIs(hook(**dict(full, **{name: (None,)})), True, name)
        self.assertIs(hook(**{name: (None,) for name in full}), True)
        self.assertIs(hook(output_folder=(None,), if_dataset_exists=["keep"]), True)        # nothing to look into yet
        self.assertIn("max_seconds is 500.0; it must be between 4 and 30", hook(min_seconds=(None,), max_seconds=[500.0], output_folder=["x"], if_dataset_exists=["replace"]))
        self.assertIs(V.BFSVoiceFiles.VALIDATE_INPUTS(folder=None), True)                  # (None,) mapped over: None
        self.assertIs(V.BFSVoiceFiles.VALIDATE_INPUTS(folder=(None,)), True)
        self.assertEqual((V.one((None,)), V.one([None]), V.one(["a"]), V.one("a"), V.one([]), V.one(())), (None, None, "a", "a", [], ()))

    def test_the_hook_checks_the_ranges_comfyui_no_longer_checks(self):
        hook = V.BFSVoiceDataset.VALIDATE_INPUTS
        ok = dict(output_folder=["x"], if_dataset_exists=["replace"])
        for name, value in (("min_seconds", 0.5), ("min_seconds", 15.5), ("max_seconds", 3.5), ("max_seconds", 30.5), ("max_seconds", 500.0),
                            ("min_seconds", float("nan")), ("max_seconds", "12"), ("min_seconds", True)):
            lo, hi = V.LIMITS[name]
            for folder in (["x"], (None,)):                                 # also when the folder is fed by a link
                got = hook(**dict(ok, output_folder=folder, **{name: [value]}))
                self.assertIsInstance(got, str, (name, value))
                self.assertIn(f"{name} is {value!r}; it must be between {lo:g} and {hi:g}.", got)
        for folder in (["x"], (None,)):
            self.assertIn("if_dataset_exists is 'overwrite'; it must be one of: replace, keep, replace even if edited.",
                          hook(output_folder=folder, if_dataset_exists=["overwrite"]))
        for lo, hi in ((1.0, 4.0), (15.0, 30.0), (1.0, 30.0), (3, 12)):
            self.assertIs(hook(**dict(ok, min_seconds=[lo], max_seconds=[hi])), True)
        self.assertIn("at least 2 more", hook(**dict(ok, min_seconds=[3.0], max_seconds=[4.5])))
        import inspect
        spec = inspect.getfullargspec(hook)
        self.assertEqual((spec.args, spec.varkw), (["cls", "output_folder", "if_dataset_exists", "min_seconds", "max_seconds",
                                                    "keep_unbroken_seconds"], None))
        types = V.BFSVoiceDataset.INPUT_TYPES()
        need = dict(types["required"], **types["optional"])
        self.assertEqual(V.LIMITS, {"min_seconds": (1.0, 15.0), "max_seconds": (4.0, 30.0), "silence_db": (20.0, 60.0),
                                    "keep_unbroken_seconds": (0.0, 30.0)})
        for name, (lo, hi) in V.LIMITS.items():
            self.assertEqual((need[name][1]["min"], need[name][1]["max"]), (lo, hi), name)
        self.assertEqual([(need[k][1]["default"], need[k][1]["step"]) for k in V.LIMITS], [(3.0, 0.5), (12.0, 0.5), (35.0, 1.0), (0.0, 0.5)])
        self.assertEqual(V.settings_problem(), "")
        self.assertEqual(V.settings_problem("keep", None, 12.0, None), "")

    def test_is_changed_always_runs_when_it_cannot_see_the_folder(self):
        changed = V.BFSVoiceDataset.IS_CHANGED
        build([("a.wav", three_tones()[None], SR)], self.tmp / "output" / "ds")
        for kwargs in (dict(output_folder=(None,), if_dataset_exists=["keep"]), dict(output_folder=["ds"], if_dataset_exists=(None,)),
                       dict(output_folder=(None,), if_dataset_exists=(None,))):
            first, second = changed(**kwargs), changed(**kwargs)
            self.assertTrue(first != first and second != second, kwargs)    # not a number: never equal, so it always runs
            self.assertIsNot(first, second)                                 # and a new one each time: ComfyUI compares the object
        for mode in ("replace", "replace even if edited"):
            self.assertEqual(changed(output_folder=(None,), if_dataset_exists=[mode], audio=(None,)), "")
        stamp = changed(output_folder=["ds"], if_dataset_exists=["keep"])
        self.assertEqual((len(stamp), stamp), (64, changed(output_folder=["ds"], if_dataset_exists=["keep"])))
        files = V.BFSVoiceFiles.IS_CHANGED
        first, second = files(folder=None, max_total_minutes=120), files(folder=None, max_total_minutes=120)
        self.assertTrue(first != first and first is not second)
        self.recordings()
        self.assertEqual(files(folder="voice_in", max_total_minutes=120), files(folder="voice_in", max_total_minutes=120))

    def test_module_loads_without_av_torchaudio_transformers(self):
        blocked = {n: None for n in ("av", "torchaudio", "transformers", "huggingface_hub", "folder_paths", "comfy", "comfy.utils",
                                     "comfy.model_management")}
        with patch.dict(sys.modules, blocked):
            mod = load_module("bfs_voice_dataset_bare")
            self.assertEqual(sorted(mod.NODE_CLASS_MAPPINGS), ["BFSVoiceDataset", "BFSVoiceFiles"])
            mod.BFSVoiceFiles.INPUT_TYPES(), mod.BFSVoiceDataset.INPUT_TYPES()
            mod._check_interrupt()
            mod._progress(3).update(1)
            self.assertEqual(len(mod.cut_recording(three_tones()[None], SR, min_seconds=3.0, max_seconds=12.0, silence_db=35.0)["candidates"]), 3)

    def test_registered_in_the_pack_with_a_guard(self):
        text = (ROOT / "__init__.py").read_text(encoding="utf-8")
        block = text[text.index("from .bfs_voice_dataset import NODE_CLASS_MAPPINGS as VOICE_NODE_CLASS_MAPPINGS"):]
        self.assertIn("from .bfs_voice_dataset import NODE_DISPLAY_NAME_MAPPINGS as VOICE_NODE_DISPLAY_NAME_MAPPINGS", block)
        self.assertIn('print(f"[BFSNodes] Voice dataset nodes not loaded: {_e!r}")', block)
        self.assertIn("VOICE_NODE_CLASS_MAPPINGS, VOICE_NODE_DISPLAY_NAME_MAPPINGS = {}, {}", block)
        self.assertEqual(text.count("**VOICE_NODE_CLASS_MAPPINGS,"), 1)
        self.assertEqual(text.count("**VOICE_NODE_DISPLAY_NAME_MAPPINGS,"), 1)
        before = text[:text.index("from .bfs_voice_dataset import")]
        self.assertTrue(before.rstrip().endswith("try:"))
        self.assertIn('version = "1.132.0"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_keep_unbroken_seconds_is_the_last_widget_and_off_by_default(self):
        ds = V.BFSVoiceDataset.INPUT_TYPES()
        self.assertEqual(list(ds["optional"]), ["audio", "names", "keep_unbroken_seconds"])
        kind, spec = ds["optional"]["keep_unbroken_seconds"]
        self.assertEqual((kind, spec["default"], spec["min"], spec["max"], spec["step"]), ("FLOAT", 0.0, 0.0, 30.0, 0.5))
        for text in ("0: off", "no pause to cut at", "GPU memory"):
            self.assertIn(text, spec["tooltip"])
        widgets = [name for group in ("required", "optional") for name, (kind, opts) in ds[group].items()     # as the frontend counts them
                   if (isinstance(kind, list) or kind in ("STRING", "FLOAT", "INT", "BOOLEAN")) and not opts.get("forceInput")]
        self.assertEqual(widgets, ["output_folder", "if_dataset_exists", "language", "whisper_model", "min_seconds", "max_seconds",
                                   "silence_db", "keep_unbroken_seconds"])
        node = V.BFSVoiceDataset()
        audio = [{"waveform": unbroken_between()[None, None], "sample_rate": SR}]
        with patch.object(V, "_make_transcriber", lambda model, language: LongEar()):
            off = node.build(["off"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0], audio=audio, names=["a.wav"])
            on = node.build(["on"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0], audio=audio, names=["a.wav"],
                            keep_unbroken_seconds=[26.0])
        wavs = lambda res: sorted(n for n in os.listdir(res["result"][0]) if n.endswith(".wav"))
        self.assertEqual((off["result"][3], wavs(off)), (2, ["a_0001.wav", "a_0002.wav"]))
        self.assertEqual((on["result"][3], wavs(on)), (3, ["a_0001.wav", "a_0002.wav", "a_0003.wav"]))
        man = json.loads(Path(on["result"][0], "bfs_voice_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual([c.get("unbroken") for c in man["clips"]], [None, None, True])
        self.assertEqual(V.BFSVoiceDataset.IS_CHANGED(output_folder=["ds"], if_dataset_exists=["replace"], keep_unbroken_seconds=[26.0]), "")

    def test_the_hook_checks_keep_unbroken_seconds_and_lets_a_linked_one_through(self):
        hook = V.BFSVoiceDataset.VALIDATE_INPUTS
        for folder in (["x"], (None,)):
            ok = dict(output_folder=folder, if_dataset_exists=["replace"], max_seconds=[12.0])
            for value in (10.0, 12.0):                                      # at max_seconds too: on, and yet it could keep nothing
                self.assertEqual(hook(**ok, keep_unbroken_seconds=[value]),
                                 f"BFS Voice Dataset: keep_unbroken_seconds ({value:g}) must be 0 (off) or more than max_seconds (12).")
            for value in (30.5, -0.5, float("nan"), True, "20"):
                self.assertEqual(hook(**ok, keep_unbroken_seconds=[value]),
                                 f"BFS Voice Dataset: keep_unbroken_seconds is {value!r}; it must be between 0 and 30.", value)
            for value in ((None,), [0.0], [12.5], [30.0]):
                self.assertIs(hook(**ok, keep_unbroken_seconds=value), True, value)
            self.assertIs(hook(**dict(ok, max_seconds=(None,)), keep_unbroken_seconds=[2.0]), True)     # checked when it runs
        import inspect
        spec = inspect.getfullargspec(hook)
        self.assertIsNone(spec.varkw)
        self.assertEqual(spec.args[-1], "keep_unbroken_seconds")            # ComfyUI passes only the names in args


class EngineTest(TempCase):
    class Model:
        """A decoder whose answer at each place is known: logits[i] says what comes after place i."""

        def __init__(self, after):
            self.after, self.calls = after, []

        def __call__(self, input_features=None, decoder_input_ids=None):
            self.calls.append(decoder_input_ids[0].tolist())
            logits = torch.zeros(1, decoder_input_ids.shape[1], 10)
            for place, (token, value) in self.after.items():
                if place < logits.shape[1]:
                    logits[0, place, token] = value
            return type("Out", (), {"logits": logits})()

    def test_confidence_is_the_mean_log_probability_of_the_text_tokens(self):
        model = self.Model({1: (1, 2.0), 2: (2, 4.0), 3: (3, 6.0)})          # after the two prefix tokens: 1, then 2, then 3
        want = sum(v - math.log(math.exp(v) + 9) for v in (2.0, 4.0, 6.0)) / 3
        feats = torch.zeros(1, 4, 8)
        got = V.token_confidence(model, feats, [7, 8, 1, 2, 3, 5, 5], 5, [9, 9])
        self.assertAlmostEqual(got, want, places=5)
        self.assertEqual(model.calls[-1], [7, 8, 1, 2, 3])                   # the prefix the model wrote; no end tokens
        got = V.token_confidence(model, feats, [1, 2, 3], 5, [7, 8])         # a transformers that strips the prefix
        self.assertAlmostEqual(got, want, places=5)
        self.assertEqual(model.calls[-1], [7, 8, 1, 2, 3])
        self.assertIsNone(V.token_confidence(model, feats, [7, 8, 5], 5, [7, 8]))    # no text at all
        self.assertIsNone(V.token_confidence(model, feats, [1, 2, 3], 5, []))        # no prefix known
        self.assertLess(V.token_confidence(self.Model({}), feats, [7, 8, 1, 2, 3], 5, []), -2.0)   # a model that is guessing

    def test_model_folder_is_found_or_downloaded_once(self):
        models, calls = str(self.tmp / "models"), []

        def download(repo_id, local_dir, allow_patterns):
            calls.append((repo_id, local_dir, allow_patterns))
            os.makedirs(local_dir, exist_ok=True)
            Path(local_dir, "config.json").write_text("{}")
            if repo_id != "someone/no-weights":
                Path(local_dir, "model.safetensors").write_bytes(b"weights")

        want = os.path.join(models, "whisper", "whisper-large-v3-turbo")
        self.assertEqual(V.resolve_whisper_dir("openai/whisper-large-v3-turbo", models, download), want)
        self.assertEqual(calls, [("openai/whisper-large-v3-turbo", want, ["*.json", "*.txt", "model.safetensors"])])
        self.assertEqual(V.resolve_whisper_dir(" openai/whisper-large-v3-turbo ", models, download), want)
        self.assertEqual(V.resolve_whisper_dir("whisper-large-v3-turbo", models, download), want)      # a name inside models/whisper
        self.assertEqual(len(calls), 1)
        own = self.tmp / "my_model"
        own.mkdir()
        (own / "config.json").write_text("{}")
        with self.assertRaises(ValueError) as cm:                           # a path without a model is not a name to fetch
            V.resolve_whisper_dir(str(own), models, download)
        self.assertIn("there is no model in it", str(cm.exception))
        (own / "pytorch_model.bin").write_bytes(b"weights")
        self.assertEqual(V.resolve_whisper_dir(str(own), models, download), str(own))
        self.assertEqual(len(calls), 1)
        os.remove(os.path.join(want, "model.safetensors"))                  # what a download that was cut off leaves behind
        self.assertEqual(V.resolve_whisper_dir("openai/whisper-large-v3-turbo", models, download), want)
        self.assertEqual(len(calls), 2)
        self.assertTrue(os.path.isfile(os.path.join(want, "model.safetensors")))
        with self.assertRaises(ValueError) as cm:
            V.resolve_whisper_dir("someone/no-weights", models, download)
        self.assertIn("there is no model.safetensors in it", str(cm.exception))
        self.assertEqual(len(calls), 3)
        nested = Path(models, "whisper", "mine", "v1")                      # a folder of your own inside models/whisper
        nested.mkdir(parents=True)
        (nested / "config.json").write_text("{}")
        (nested / "model.safetensors").write_bytes(b"weights")
        self.assertEqual(V.resolve_whisper_dir("mine/v1", models, download), os.path.join(models, "whisper", "mine/v1"))
        self.assertEqual(len(calls), 3)
        with self.assertRaises(ValueError):
            V.resolve_whisper_dir("  ", models, download)

    def test_engine_is_closed_when_a_clip_fails(self):
        closed = []

        class Engine(FakeEar):
            def close(self):
                closed.append(len(self.heard))

        audio = [{"waveform": three_tones()[None, None], "sample_rate": SR}]
        with patch.object(V, "_make_transcriber", lambda model, language: Engine([None, RuntimeError("boom")])):
            with self.assertRaises(RuntimeError):
                V.BFSVoiceDataset().build(["ds"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0], audio=audio)
        self.assertEqual(closed, [2])
        with patch.object(V, "_make_transcriber", lambda model, language: Engine()):
            V.BFSVoiceDataset().build(["ds"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0], audio=audio)
        self.assertEqual(closed, [2, 3])
        made = []
        with patch.object(V, "_make_transcriber", lambda model, language: made.append(1)):
            with self.assertRaises(ValueError):                             # nothing to hear: no model is loaded at all
                V.BFSVoiceDataset().build(["quiet"], ["replace"], ["en"], ["m"], [3.0], [12.0], [35.0],
                                          audio=[{"waveform": silence(8)[None, None], "sample_rate": SR}])
        self.assertEqual(made, [])

    def test_a_note_from_the_real_engine_reaches_the_report_through_the_node(self):
        class Noting(FakeEar):                      # as WhisperTranscriber: the note is known after the clips were heard
            @property
            def note(self):
                return f"Whisper heard more than one language (en in {len(self.heard)} clips, de in 1 clips)" if self.heard else ""

            @note.setter
            def note(self, value):
                pass

        made = []
        audio = [{"waveform": three_tones()[None, None], "sample_rate": SR}]
        with patch.object(V, "_make_transcriber", lambda model, language: made.append((model, language)) or Noting()):
            out = V.BFSVoiceDataset().build(["ds"], ["replace"], ["  "], ["m"], [3.0], [12.0], [35.0], audio=audio)
        self.assertIn("Warnings:\n  Whisper heard more than one language (en in 3 clips, de in 1 clips)", out["result"][1])
        self.assertEqual(made, [("m", "en")])       # a blank language is English, like an empty one
        self.assertIn("Language: en.", out["result"][1])

    def test_a_note_from_the_engine_reaches_the_report(self):
        ear = FakeEar()
        ear.note = "confidence was not measured: KeyError('x')"
        res = build([("a.wav", three_tones()[None], SR)], self.tmp / "output" / "ds", ear)
        self.assertIn("confidence was not measured: KeyError('x')", res["report"])


LANGS = {"en": 101, "de": 102}


class FakeTokenizer:
    def __init__(self, fails=False):
        self.calls, self.prefix_tokens, self.fails = [], [100, 160], fails

    def set_prefix_tokens(self, language=None, task=None, predict_timestamps=None):
        if self.fails:
            raise KeyError("prefix")
        self.calls.append((language, task, predict_timestamps))
        self.prefix_tokens = [100] + ([LANGS[language]] if language else []) + [150, 160]


class FakeProcessor:
    def __init__(self, fails=False):
        self.tokenizer, self.seen, self.decoded = FakeTokenizer(fails), [], []

    def __call__(self, array, sampling_rate=None, return_tensors=None, return_attention_mask=None):
        self.seen.append((len(array), sampling_rate, return_tensors, return_attention_mask))
        return type("Features", (), {"input_features": torch.zeros(1, 4, 8), "attention_mask": torch.ones(1, 8)})()

    def batch_decode(self, ids, skip_special_tokens=False):
        self.decoded.append((ids[0].tolist(), skip_special_tokens))
        return ["hello there my friend"]


class FakeWhisper:
    """Answers [1, 2, 3] without its prefix (as transformers 4.57 and 5.22 do) and hears the language it is told to."""

    def __init__(self, many=True, hears="de", languages=True):
        cfg = {"is_multilingual": many, "decoder_start_token_id": 100}
        if languages:
            cfg["lang_to_id"] = {f"<|{k}|>": v for k, v in LANGS.items()}
        self.generation_config = type("Generation", (), cfg)()
        self.config = type("Config", (), {"eos_token_id": 50})()
        self.hears, self.generated, self.forward, self.where, self.halved = hears, [], [], [], False

    def eval(self):
        return self

    def to(self, device):
        self.where.append(str(device))
        return self

    def half(self):
        self.halved = True
        return self

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, features, attention_mask=None, **options):
        self.generated.append((tuple(features.shape), attention_mask is not None, options))
        return torch.tensor([[1, 2, 3]])

    def __call__(self, input_features=None, decoder_input_ids=None):
        self.forward.append(decoder_input_ids[0].tolist())
        logits = torch.zeros(1, decoder_input_ids.shape[1], 200)
        if decoder_input_ids.shape[1] == 1:                         # asked which language comes first
            logits[0, -1, LANGS[self.hears]] = 5.0
            logits[0, -1, 7] = 9.0                                  # a token that is not a language does not count
        return type("Out", (), {"logits": logits})()


class WhisperCallsTest(unittest.TestCase):
    def engine(self, language, **kw):
        fails = kw.pop("tokenizer_fails", False)
        self.proc, self.model = FakeProcessor(fails), FakeWhisper(**kw)
        return V.WhisperTranscriber("some/dir", language, "cpu", load=lambda d: (self.proc, self.model))

    def test_a_named_language_is_given_to_whisper_and_to_the_confidence(self):
        ear = self.engine(" EN ")
        text, confidence = ear(speech(1.0, sr=48000), 48000)
        self.assertEqual(text, "hello there my friend")
        self.assertEqual(self.proc.seen, [(16000, 16000, "pt", True)])                  # one second, brought to 16 kHz
        self.assertEqual(self.model.generated, [((1, 4, 8), True, {"task": "transcribe", "language": "en"})])
        self.assertEqual(self.proc.decoded, [([1, 2, 3], True)])
        self.assertEqual(self.model.forward, [[100, 101, 150, 160, 1, 2, 3]])           # the text after ITS language's prefix
        self.assertAlmostEqual(confidence, -math.log(200), places=4)
        ear(speech(1.0), SR)
        self.assertEqual(self.proc.tokenizer.calls, [("en", "transcribe", False)])      # asked once, not per clip
        self.assertEqual(self.proc.seen[1][0], 16000)
        self.assertEqual((ear.note, self.model.where, self.model.halved), ("", ["cpu"], False))
        ear.close()
        self.assertEqual(self.model.where, ["cpu", "cpu"])
        self.assertIsNone(ear.model)

    def test_auto_hears_the_language_first_and_uses_it_for_both(self):
        for name in ("auto", "", "AUTO "):
            ear = self.engine(name, hears="de")
            _text, confidence = ear(speech(1.0), SR)
            self.assertEqual(self.model.generated[0][2], {"task": "transcribe", "language": "de"}, name)
            self.assertEqual(self.model.forward, [[100], [100, 102, 150, 160, 1, 2, 3]], name)
            self.assertAlmostEqual(confidence, -math.log(200), places=4)
            self.assertEqual(ear.note, "")
        self.model.hears = "en"
        ear(speech(1.0), SR)
        ear(speech(1.0), SR)
        self.assertEqual(self.model.generated[-1][2], {"task": "transcribe", "language": "en"})
        self.assertEqual(ear.note, "Whisper heard more than one language (en in 2 clips, de in 1 clips); set language if that is wrong")

    def test_auto_without_a_language_list_lets_whisper_guess_and_says_the_confidence_is_missing(self):
        ear = self.engine("auto", languages=False)
        _text, confidence = ear(speech(1.0), SR)
        ear(speech(1.0), SR)
        self.assertIsNone(confidence)
        self.assertEqual(self.model.generated[0][2], {"task": "transcribe"})
        self.assertEqual(self.model.forward, [])                                        # no measuring on a guess
        self.assertEqual(ear.note.count("confidence was not measured with language auto"), 1)

    def test_on_a_cuda_device_the_model_runs_in_half_precision(self):
        proc, model = FakeProcessor(), FakeWhisper()
        ear = V.WhisperTranscriber("some/dir", "en", "cuda", load=lambda d: (proc, model))     # built only: no card is needed for that
        self.assertEqual((model.where, model.halved, str(ear.device)), (["cuda"], True, "cuda"))
        proc, model = FakeProcessor(), FakeWhisper()
        V.WhisperTranscriber("some/dir", "en", None, load=lambda d: (proc, model))
        self.assertEqual((model.where, model.halved), (["cpu"], False))

    def test_an_english_only_model_gets_no_language_and_no_task(self):
        ear = self.engine("en", many=False)
        _text, confidence = ear(speech(1.0), SR)
        self.assertEqual(self.model.generated[0][2], {})
        self.assertEqual(self.proc.tokenizer.calls, [])
        self.assertEqual(self.model.forward, [[100, 160, 1, 2, 3]])
        self.assertIsNotNone(confidence)
        ear = self.engine("auto", many=False)
        ear(speech(1.0), SR)
        self.assertEqual((self.model.generated[0][2], self.model.forward, ear.note), ({}, [[100, 160, 1, 2, 3]], ""))

    def test_a_confidence_that_cannot_be_measured_is_said(self):
        ear = self.engine("en", tokenizer_fails=True)
        _text, confidence = ear(speech(1.0), SR)
        ear(speech(1.0), SR)
        self.assertIsNone(confidence)
        self.assertEqual(ear.note, "confidence was not measured: KeyError('prefix'); confidence was not measured: the start of Whisper's answer is not known")
        ear = self.engine("en")
        self.model.__class__ = type("Broken", (FakeWhisper,), {"__call__": lambda s, **k: (_ for _ in ()).throw(RuntimeError("forward"))})
        self.assertEqual(ear(speech(1.0), SR), ("hello there my friend", None))
        self.assertEqual(ear.note, "confidence was not measured: RuntimeError('forward')")

    def test_the_engine_is_built_on_comfys_device_after_asking_for_memory(self):
        calls = []
        device = torch.device("cpu")
        mm = type(sys)("comfy.model_management")
        mm.get_torch_device = lambda: device
        mm.free_memory = lambda amount, dev: calls.append((amount, dev))
        comfy = type(sys)("comfy")
        comfy.model_management = mm
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}):
            self.assertIs(V._torch_device(), device)
        self.assertEqual(calls, [(4 * 1024 ** 3, device)])
        with patch.dict(sys.modules, {"comfy": None, "comfy.model_management": None}):
            self.assertEqual(V._torch_device(), torch.device("cpu"))
        made = []
        with patch.object(V, "_comfy_dirs", lambda: ("in", "out", "MODELS")), patch.object(V, "_torch_device", lambda: "the device"), \
                patch.object(V, "resolve_whisper_dir", lambda ref, models: made.append((ref, models)) or "the dir"), \
                patch.object(V, "WhisperTranscriber", lambda *a: made.append(a) or "engine"):
            self.assertEqual(V._make_transcriber("some/model", "de"), "engine")
        self.assertEqual(made, [("some/model", "MODELS"), ("the dir", "de", "the device")])

    def test_the_heard_language_is_the_likeliest_language_token(self):
        model = FakeWhisper(hears="en")
        self.assertEqual(V.heard_language(model, torch.zeros(1, 4, 8)), "en")
        model.hears = "de"
        self.assertEqual(V.heard_language(model, torch.zeros(1, 4, 8)), "de")
        self.assertEqual(model.forward, [[100], [100]])


class DocsTest(unittest.TestCase):
    def test_docs_say_what_matters(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("BFS Voice Files / BFS Voice Dataset (1.129.0)", readme)
        for name in ("BFSVoiceFiles.md", "BFSVoiceDataset.md"):
            self.assertTrue((ROOT / "web" / "js" / "docs" / name).is_file(), name)
        doc = (ROOT / "web" / "js" / "docs" / "BFSVoiceDataset.md").read_text(encoding="utf-8")
        for text in ("16000", "does not remove", "another voice", "replace even if edited", "keep", "bfs_voice_dataset.json",
                     "NAME_0001.wav", "VoxCPM Dataset Maker", ".bfs_voice_old_", "a clip's audio", "on every queue",
                     "If anything fails they are put back", "also when a list\n  names them", "bypass them",
                     "`lora_alpha` at 16", "`max_steps` 3000", "needs far more steps than there are clips",
                     "Raise `max_seconds` (up to 30), or lower `silence_db`", "does not switch off a LoRA",
                     "In that run the loss", "A loss of 0.0000\nor NaN is another matter", "on `keep`\n  nothing is cut"):
            self.assertIn(text, doc, text)
        files_doc = (ROOT / "web" / "js" / "docs" / "BFSVoiceFiles.md").read_text(encoding="utf-8")
        self.assertIn("run again on every queue", files_doc)
        tip = V.BFSVoiceDataset.INPUT_TYPES()["required"]["if_dataset_exists"][1]["tooltip"]
        self.assertIn("edited a text or a clip's audio, deleted a clip", tip)
        self.assertNotIn("10 x", doc)                               # the first advice on steps: far too low
        self.assertNotIn("stays near the same value", doc)          # one run's observation, not a property of the trainer
        for text in ("16000", "Mel-Band RoFormer", "sample_rate", "`lora_alpha` 16", "about 3000 steps"):
            self.assertIn(text, readme, text)

    def test_docs_say_how_unbroken_speech_is_kept(self):
        doc = (ROOT / "web" / "js" / "docs" / "BFSVoiceDataset.md").read_text(encoding="utf-8")
        for text in ("keep_unbroken_seconds", "## Speech with no pause", "quietest moment", '"Kept whole"', '"tried whole"',
                     "fewer passes over each clip", "as many steps as there are clips (at least 100)", "another `output_folder`"):
            self.assertIn(text, doc, text)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for text in ("(1.130.0)", "keep_unbroken_seconds", "fewer passes over each"):
            self.assertIn(text, readme, text)

    def test_docs_say_that_a_recording_still_being_copied_stops_the_run(self):
        doc = (ROOT / "web" / "js" / "docs" / "BFSVoiceFiles.md").read_text(encoding="utf-8")
        for text in ("changed less than 30 seconds ago", "still being copied", "reads without any error", "a copy that stalls",
                     "compare the length", "Any file directly in the folder counts", "temporary name",
                     "when nothing in the folder has changed for 30\n  seconds", "clock differs", "filled by another node",
                     "started after the check"):
            self.assertIn(text, doc, text)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for text in ("(1.130.1)", "any file directly in the\nfolder was changed less than 30 seconds ago"):
            self.assertIn(text, readme, text)
        for stale in (doc, readme, V.BFSVoiceFiles.INPUT_TYPES()["required"]["folder"][1]["tooltip"]):
            self.assertNotIn("Wait until the copy has finished", stale)


if __name__ == "__main__":
    unittest.main()
