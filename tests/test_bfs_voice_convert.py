from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import re
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name="bfs_voice_convert"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bfs_voice_convert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = load_module()
SR = 16000


def voice(f0, seconds, sr=SR, level=0.2, vibrato=0.03, noise=0.0, seed=0, fundamental=True):
    """A voice-like sound: harmonics of f0 with a slow wobble, 10 ms fades at both ends."""
    n = int(round(seconds * sr))
    t = torch.arange(n, dtype=torch.float64) / sr
    f = f0 * (1 + vibrato * torch.sin(2 * math.pi * 3 * t))
    phase = 2 * math.pi * torch.cumsum(f, 0) / sr
    x = sum((1.0 / k) * torch.sin(k * phase) for k in range(1 if fundamental else 2, 9) if k * f0 * 1.05 < sr / 2)
    x = level * x / x.abs().max()
    edge = min(n // 2, int(0.01 * sr))
    if edge:
        ramp = torch.linspace(0, 1, edge, dtype=torch.float64)
        x[:edge] *= ramp
        x[-edge:] *= ramp.flip(0)
    if noise:
        x = x + noise * torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return x.float()


def quiet(seconds, sr=SR):
    return torch.zeros(int(round(seconds * sr)))


def hiss(seconds, sr=SR, level=0.05, seed=1):
    return level * torch.randn(int(round(seconds * sr)), generator=torch.Generator().manual_seed(seed))


def join(*parts):
    return torch.cat(parts)


def pitched(hz):
    return hz[hz > 0]


def at(seconds, sr=SR):
    return int(round(seconds * sr))


class PitchTest(unittest.TestCase):
    def assert_reads(self, x, sr, f0, share=0.95, msg=None):
        hz = V.track_pitch(x, sr)
        inner = hz[10:-10]                                   # away from the ends of the sound
        v = pitched(inner)
        self.assertGreaterEqual(len(v) / len(inner), share, msg)
        close = np.abs(v / f0 - 1) < 0.05                    # the wobble is 3 % each way
        self.assertGreaterEqual(close.mean(), 0.95, msg)
        self.assertAlmostEqual(float(np.median(v)) / f0, 1.0, delta=0.02, msg=msg)

    def test_the_pitch_of_a_voice_is_read_from_low_to_high(self):
        for f0 in (80, 120, 220, 330, 500):
            self.assert_reads(voice(f0, 1.5), SR, f0, msg=f0)

    def test_the_sample_rate_of_the_sound_does_not_matter(self):
        for sr in (16000, 44100, 48000):
            for f0 in (120, 330):
                self.assert_reads(voice(f0, 1.5, sr=sr), sr, f0, msg=(sr, f0))

    def test_noise_under_the_voice_does_not_change_the_pitch(self):
        for f0 in (80, 120, 220, 330, 500, 800):
            self.assert_reads(voice(f0, 1.5, noise=0.03), SR, f0, share=0.9, msg=f0)
        for f0 in (500, 650):                                # more noise: a high voice must not read an octave low
            self.assert_reads(voice(f0, 1.5, noise=0.05), SR, f0, share=0.9, msg=f0)

    def test_noise_and_silence_have_no_pitch(self):
        low = torch.nn.functional.avg_pool1d(torch.randn(1, 1, SR * 2 * 40, generator=torch.Generator().manual_seed(3)), 40)[0, 0] * 0.3
        for name, x in (("hiss", hiss(2.0, level=0.1)), ("silence", quiet(2.0)), ("rumble", low)):
            hz = V.track_pitch(x, SR)
            self.assertLess(len(pitched(hz)) / len(hz), 0.02, name)

    def test_a_voice_without_its_fundamental_reads_at_the_fundamental(self):
        self.assert_reads(voice(200, 1.5, fundamental=False), SR, 200)

    def test_there_is_pitch_only_where_the_voice_sounds(self):
        x = join(quiet(1.0), voice(220, 1.0), quiet(1.0))
        hz = V.track_pitch(x, SR)
        times = np.flatnonzero(hz > 0) * V.STEP_S
        self.assertGreater(len(times), 80)
        self.assertGreaterEqual(times.min(), 0.96)           # the steps sit on the sound, not half a frame before or after it
        self.assertLessEqual(times.min(), 1.02)
        self.assertGreaterEqual(times.max(), 1.985)
        self.assertLessEqual(times.max(), 2.04)

    def test_there_is_one_step_for_every_10_ms(self):
        self.assertEqual(V.STEP_S, 0.01)
        for sr, seconds in ((16000, 1.0), (44100, 2.5), (48000, 0.3)):
            self.assertEqual(len(V.track_pitch(voice(220, seconds, sr=sr), sr)), int(seconds * 100), (sr, seconds))

    def test_three_minutes_take_well_under_half_a_minute(self):
        x = voice(220, 180.0)
        start = time.perf_counter()
        hz = V.track_pitch(x, SR)
        self.assertLess(time.perf_counter() - start, 30.0)
        self.assertEqual(len(hz), 18000)

    def test_a_sound_shorter_than_one_frame_gives_no_step_and_no_error(self):
        self.assertEqual(len(V.track_pitch(voice(220, 0.03), SR)), 0)
        self.assertEqual(len(V.track_pitch(torch.zeros(0), SR)), 0)

    def test_the_sound_is_not_changed_and_numbers_come_back(self):
        x = voice(220, 1.0)
        before = x.clone()
        hz = V.track_pitch(x, SR)
        self.assertTrue(torch.equal(x, before))
        self.assertIsInstance(hz, np.ndarray)
        self.assertTrue(np.isfinite(hz).all())
        self.assertTrue(((hz == 0) | ((hz >= 60) & (hz <= 1000))).all())

    def test_the_steps_with_a_pitch_begin_and_end_with_the_voice_to_the_hundredth_of_a_second(self):
        for f0 in (120, 220):                                    # the voice sounds from 1.0 to 2.0 s
            times = np.flatnonzero(V.track_pitch(join(quiet(1.0), voice(f0, 1.0), quiet(1.0)), SR) > 0) * V.STEP_S
            self.assertGreaterEqual(times.min(), 0.965, f0)      # frames 10 ms off would begin or end a step early
            self.assertLessEqual(times.min(), 1.005, f0)
            self.assertGreaterEqual(times.max(), 1.995, f0)
            self.assertLessEqual(times.max(), 2.015, f0)

    def test_a_buzz_deep_in_noise_has_no_pitch_and_with_less_noise_it_has(self):
        square = (0.1 * torch.sign(torch.sin(2 * math.pi * 150 * torch.arange(2 * SR) / SR))).float()
        self.assertGreater(len(pitched(V.track_pitch(square + hiss(2.0, level=0.05), SR))), 190)
        self.assertEqual(len(pitched(V.track_pitch(square + hiss(2.0, level=0.12), SR))), 0)     # its dip is not deep enough


LOW, HIGH = 120, 330              # the two voices of these tests
ONLY_LOW = {"pitch_low_hz": 60.0, "pitch_high_hz": 200.0}
ONLY_HIGH = {"pitch_low_hz": 200.0, "pitch_high_hz": 1000.0}
ALL = {"pitch_low_hz": 60.0, "pitch_high_hz": 1000.0}


def turns():
    """Two voices taking turns with half a second of silence around each: low at 0.5 and 3.5, high at 2.0 and 5.0."""
    parts, cores = [quiet(0.5)], {LOW: [], HIGH: []}
    for k, f0 in enumerate((LOW, HIGH, LOW, HIGH)):
        start = sum(len(p) for p in parts) / SR
        parts += [voice(f0, 1.0, seed=k), quiet(0.5)]
        cores[f0].append((start + 0.06, start + 0.94))
    return join(*parts), cores


def pick(x, sr=SR, silence_db=35.0, **settings):
    wave = x if x.dim() == 2 else x[None]
    return V.pick_voice(wave, sr, silence_db=silence_db, **{**ALL, **settings})


def mask_between(result, a, b, sr=SR):
    return result["pick"]["mask"][at(a, sr):at(b, sr)]


class PickTest(unittest.TestCase):
    def test_a_range_around_one_voice_picks_exactly_its_stretches(self):
        x, cores = turns()
        for settings, mine, other in ((ONLY_LOW, LOW, HIGH), (ONLY_HIGH, HIGH, LOW)):
            r = pick(x, **settings)
            for a, b in cores[mine]:
                self.assertTrue(bool((mask_between(r, a, b) == 1).all()), (mine, a))
            for a, b in cores[other]:
                self.assertTrue(bool((mask_between(r, a - 0.06, b + 0.06) == 0).all()), (other, a))
            self.assertEqual([s[3] for s in r["pick"]["stretches"] if s[2] > 0],
                             ["picked" if (f0 == mine) else "left" for f0 in (LOW, HIGH, LOW, HIGH)])

    def test_the_defaults_pick_all_speech(self):
        x, cores = turns()
        r = pick(x)
        for a, b in cores[LOW] + cores[HIGH]:
            self.assertTrue(bool((mask_between(r, a, b) == 1).all()), a)
        self.assertTrue(bool((mask_between(r, 0.0, 0.3) == 0).all()))          # the silence before is not speech

    def test_voice_and_rest_add_up_to_the_sound_and_voice_is_silent_outside_the_pick(self):
        x, _ = turns()
        x = x + hiss(len(x) / SR, level=0.002)
        r = pick(x, **ONLY_LOW)
        voice_, rest, mask = r["voice"], r["rest"], r["pick"]["mask"]
        self.assertEqual(voice_.shape, (1, len(x)))
        self.assertEqual(rest.shape, (1, len(x)))
        self.assertLess(float((voice_ + rest - x[None]).abs().max()), 1e-6)
        self.assertTrue(bool((voice_[0][mask == 0] == 0).all()))
        self.assertTrue(bool((rest[0][mask == 1].abs() < 1e-6).all()))
        self.assertGreater(float(voice_.abs().max()), 0.1)
        self.assertGreater(float(rest.abs().max()), 0.1)

    def test_two_voices_without_a_pause_between_them_are_still_parted(self):
        x = join(quiet(0.5), voice(LOW, 1.0), voice(HIGH, 1.0), quiet(0.5))
        r = pick(x, **ONLY_LOW)
        mask = r["pick"]["mask"]
        self.assertTrue(bool((mask[at(0.56):at(1.44)] == 1).all()))
        self.assertTrue(bool((mask[at(1.56):at(2.44)] == 0).all()))
        crossing = int(np.flatnonzero((mask[at(1.0):at(2.0)] < 0.5).numpy())[0]) / SR + 1.0
        self.assertAlmostEqual(crossing, 1.5, delta=0.04)                  # at the dip where one stops and the other starts
        r = pick(x, **ONLY_HIGH)
        self.assertTrue(bool((r["pick"]["mask"][at(0.56):at(1.44)] == 0).all()))
        self.assertTrue(bool((r["pick"]["mask"][at(1.56):at(2.44)] == 1).all()))

    def test_a_short_slip_of_the_pitch_does_not_make_a_hole(self):
        x = join(quiet(0.5), voice(LOW, 1.0), voice(2 * LOW, 0.1), voice(LOW, 1.0), quiet(0.5))
        r = pick(x, **ONLY_LOW)
        self.assertTrue(bool((mask_between(r, 0.56, 2.54) == 1).all()))

    def test_half_a_second_of_the_other_voice_does_make_a_hole(self):
        x = join(quiet(0.5), voice(LOW, 1.0), voice(HIGH, 0.5), voice(LOW, 1.0), quiet(0.5))
        r = pick(x, **ONLY_LOW)
        self.assertTrue(bool((mask_between(r, 0.56, 1.44) == 1).all()))
        self.assertTrue(bool((mask_between(r, 1.58, 1.92) == 0).all()))
        self.assertTrue(bool((mask_between(r, 2.06, 2.94) == 1).all()))

    def test_noise_between_two_picked_stretches_is_taken_and_beside_the_other_voice_it_is_left(self):
        burst = hiss(0.2, level=0.05)
        x = join(quiet(0.5), voice(LOW, 1.0), quiet(0.1), burst, quiet(0.1), voice(LOW, 1.0), quiet(0.5))
        r = pick(x, **ONLY_LOW)
        self.assertTrue(bool((mask_between(r, 0.56, 2.84) == 1).all()))
        x = join(quiet(0.5), voice(LOW, 1.0), quiet(0.05), burst, quiet(0.05), voice(HIGH, 1.0), quiet(0.5))
        r = pick(x, **ONLY_LOW)
        self.assertTrue(bool((mask_between(r, 0.56, 1.44) == 1).all()))
        self.assertTrue(bool((mask_between(r, 1.56, 1.74) == 0).all()))         # the burst: the stretch stops in the first pause on its way
        self.assertTrue(bool((mask_between(r, 1.8, 2.8) == 0).all()))
        r = pick(x, **ONLY_HIGH)                                                # and from the other side
        self.assertTrue(bool((mask_between(r, 1.86, 2.74) == 1).all()))
        self.assertTrue(bool((mask_between(r, 1.56, 1.74) == 0).all()))

    def test_noise_right_after_a_picked_voice_goes_with_it_for_a_moment(self):
        x = join(quiet(0.5), voice(LOW, 1.0), hiss(1.0, level=0.03), quiet(0.5))        # a breath or an s, then more noise
        r = pick(x, **ONLY_LOW)
        self.assertTrue(bool((mask_between(r, 0.56, 1.7) == 1).all()))
        self.assertTrue(bool((mask_between(r, 2.0, 3.0) == 0).all()))                   # at most 0.3 s of it, and a little room

    def test_a_click_is_no_stretch(self):
        x = quiet(2.0)
        x[at(1.0):at(1.0) + 40] = 0.5
        r = pick(x)
        self.assertEqual(float(r["pick"]["mask"].max()), 0.0)
        self.assertEqual(r["pick"]["middle_hz"], 0.0)
        blip = pick(join(quiet(0.5), voice(220, 0.05), quiet(0.5)))              # a voice for a twentieth of a second: too short to be speech
        self.assertEqual(float(blip["pick"]["mask"].max()), 0.0)
        self.assertIn("No speech with a pitch was found", blip["report"])
        word = pick(join(quiet(0.5), voice(220, 0.12), quiet(0.5)))              # a little longer, and it is
        self.assertEqual(float(word["pick"]["mask"].max()), 1.0)
        self.assertAlmostEqual(word["pick"]["middle_hz"] / 220, 1.0, delta=0.03)

    def test_sound_below_the_pause_threshold_is_never_picked_whatever_its_pitch(self):
        x = join(quiet(0.5), voice(LOW, 1.0), quiet(1.0), voice(LOW, 1.0, level=0.2 * 10 ** (-30 / 20)), quiet(1.0))
        r = pick(x, silence_db=25.0)
        self.assertTrue(bool((mask_between(r, 0.56, 1.44) == 1).all()))
        self.assertTrue(bool((mask_between(r, 2.5, 3.5) == 0).all()))
        r = pick(x, silence_db=45.0)                                                    # asked to count it as voice
        self.assertTrue(bool((mask_between(r, 2.56, 3.44) == 1).all()))

    def test_the_fades_are_20_ms_rise_evenly_and_lie_outside_the_voice(self):
        for sr in (16000, 44100):
            x = join(quiet(0.5, sr), voice(LOW, 1.0, sr=sr), quiet(0.5, sr))
            mask = pick(x, sr=sr)["pick"]["mask"].numpy()
            part = np.flatnonzero((mask > 0) & (mask < 1))
            rise, fall = part[part < at(1.0, sr)], part[part > at(1.0, sr)]
            for edge in (rise, fall):
                self.assertAlmostEqual(len(edge) / sr, 0.02, delta=0.0015, msg=sr)
                self.assertEqual(edge[-1] - edge[0] + 1, len(edge))               # one fade, not several
            self.assertTrue((np.diff(mask[rise]) > 0).all())
            self.assertTrue((np.diff(mask[fall]) < 0).all())
            self.assertAlmostEqual(float(mask[rise[len(rise) // 2]]), 0.5, delta=0.05)
            self.assertLess(rise[-1] / sr, 0.5)                                    # done before the voice starts
            self.assertGreater(fall[0] / sr, 1.5)                                  # and begun after it has ended
            self.assertGreater(rise[0] / sr, 0.4)                                  # 0.05 s of room before
            self.assertLess(fall[-1] / sr, 1.65)                                   # 0.10 s after

    def test_there_is_no_fade_at_the_very_start_or_end_of_the_sound(self):
        x = voice(LOW, 1.5)
        mask = pick(x)["pick"]["mask"]
        self.assertEqual(float(mask[0]), 1.0)
        self.assertEqual(float(mask[-1]), 1.0)
        self.assertTrue(bool((mask == 1).all()))

    def test_picked_stretches_a_twentieth_of_a_second_apart_are_one(self):
        mask = V.make_mask([(1.0, 2.0), (2.05, 3.0)], at(4.0), SR)
        self.assertTrue(bool((mask[at(1.03):at(2.97)] == 1).all()))
        mask = V.make_mask([(1.0, 2.0), (2.5, 3.0)], at(4.0), SR)                   # half a second apart: two
        self.assertTrue(bool((mask[at(2.0):at(2.5)] == 0).all()))
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask.shape, (at(4.0),))

    def test_both_channels_get_the_same_mask(self):
        x, cores = turns()
        stereo = torch.stack([x, 0.25 * x.flip(0)])                               # the second channel is another sound
        r = pick(stereo, **ONLY_LOW)
        mono = pick(x, **ONLY_LOW)
        self.assertEqual(r["voice"].shape, stereo.shape)
        self.assertEqual(r["rest"].shape, stereo.shape)
        mask = r["pick"]["mask"]
        for ch in (0, 1):
            self.assertLess(float((r["voice"][ch] - stereo[ch] * mask).abs().max()), 1e-7, ch)
        self.assertGreater(float(mask.max()), 0.99)
        self.assertEqual(r["pick"]["sample_rate"], SR)
        self.assertEqual(mask.shape, (stereo.shape[1],))
        self.assertTrue(mono["pick"]["mask"].shape == mask.shape)

    def test_other_sample_rates_keep_their_rate_and_length(self):
        for sr in (44100, 48000):
            x = join(quiet(0.5, sr), voice(LOW, 1.0, sr=sr), quiet(0.5, sr), voice(HIGH, 1.0, sr=sr), quiet(0.5, sr))
            r = pick(x, sr=sr, **ONLY_LOW)
            self.assertEqual(r["voice"].shape, (1, len(x)))
            self.assertEqual(r["pick"]["sample_rate"], sr)
            self.assertTrue(bool((mask_between(r, 0.56, 1.44, sr) == 1).all()), sr)
            self.assertTrue(bool((mask_between(r, 1.9, 3.1, sr) == 0).all()), sr)

    def test_nothing_found_is_an_empty_pick_and_no_error(self):
        for name, x in (("silence", quiet(2.0)), ("hiss", hiss(2.0)), ("too short", voice(LOW, 0.03)), ("nothing", torch.zeros(0))):
            r = pick(x)
            self.assertEqual(float(r["pick"]["mask"].sum()), 0.0, name)
            self.assertEqual(r["voice"].shape, (1, len(x)), name)
            self.assertEqual(float(r["voice"].abs().sum()), 0.0, name)
            self.assertTrue(torch.equal(r["rest"][0], x), name)
            self.assertEqual(r["pick"]["level"], 0.0, name)
            self.assertEqual(r["pick"]["middle_hz"], 0.0, name)
            self.assertIn("No speech with a pitch was found", r["report"], name)

    def test_a_range_that_holds_no_voice_picks_nothing(self):
        x, _ = turns()
        r = pick(x, pitch_low_hz=600.0, pitch_high_hz=1000.0)
        self.assertEqual(float(r["pick"]["mask"].sum()), 0.0)
        self.assertIn("Nothing was picked", r["report"])
        self.assertTrue(torch.equal(r["rest"][0], x))

    def test_level_is_the_loudness_of_the_picked_part_and_the_middle_pitch_is_the_picked_voice(self):
        x, _ = turns()
        r = pick(x, **ONLY_LOW)
        mask = r["pick"]["mask"]
        want = float(x[mask > 0.5].double().pow(2).mean().sqrt())
        self.assertAlmostEqual(r["pick"]["level"], want, delta=want * 1e-4)
        self.assertGreater(r["pick"]["level"], 0.03)
        self.assertAlmostEqual(r["pick"]["middle_hz"] / LOW, 1.0, delta=0.03)
        self.assertAlmostEqual(pick(x, **ONLY_HIGH)["pick"]["middle_hz"] / HIGH, 1.0, delta=0.03)

    def test_the_stretches_are_listed_with_their_times_pitch_and_kind(self):
        x, _ = turns()
        r = pick(x, **ONLY_LOW)
        got = [s for s in r["pick"]["stretches"] if s[2] > 0]
        self.assertEqual(len(got), 4)
        for (start, end, hz, kind), want_start, f0 in zip(got, (0.5, 2.0, 3.5, 5.0), (LOW, HIGH, LOW, HIGH)):
            self.assertAlmostEqual(start, want_start, delta=0.06)
            self.assertAlmostEqual(end, want_start + 1.0, delta=0.06)
            self.assertAlmostEqual(hz / f0, 1.0, delta=0.03)
        report = r["report"]
        self.assertIn("00:00.5-00:01.5", report)
        self.assertIn("picked", report)
        self.assertIn("left", report)
        self.assertRegex(report, r"00:02\.0-00:03\.0\s+3[23]\d Hz\s+left")
        self.assertRegex(report, r"00:03\.5-00:04\.5\s+1[12]\d Hz\s+picked")

    def test_the_report_names_two_groups_of_pitch_and_the_value_to_set_between_them(self):
        x, _ = turns()
        report = pick(x)["report"]
        self.assertIn("Two groups of pitch", report)
        self.assertRegex(report, r"around 1[12]\d Hz")
        self.assertRegex(report, r"around 3[23]\d Hz")
        self.assertIn("To pick only the lower one set pitch_high_hz to 200", report)     # the middle of 120 and 330, to the nearest 5
        self.assertIn("only the higher one: pitch_low_hz 200", report)
        self.assertRegex(report, r"speech with a pitch: (3\.9|4\.\d) s")

    def test_the_report_names_no_groups_for_one_voice(self):
        for up in (1.12, 1.5):                                                                # the same voice two and seven semitones up
            x = join(quiet(0.5), voice(LOW, 1.5), quiet(0.5), voice(LOW * up, 1.5), quiet(0.5))
            report = pick(x)["report"]
            self.assertNotIn("Two groups of pitch", report, up)
            self.assertIn("One group of pitch", report, up)

    def test_two_groups_are_found_also_when_some_speech_lies_between_them(self):
        parts = [quiet(0.5)]
        for f0, seconds in ((110, 1.2), (125, 1.2), (150, 0.3), (190, 0.2), (250, 0.3), (300, 1.2), (340, 1.2), (115, 1.0), (320, 1.0)):
            parts += [voice(f0, seconds), quiet(0.4)]
        report = pick(join(*parts))["report"]
        self.assertIn("Two groups of pitch", report)
        self.assertRegex(report, r"around 1[12]\d Hz")
        self.assertRegex(report, r"around 3[0-3]\d Hz")
        value = float(report.split("set pitch_high_hz to ")[1].split(";")[0])
        self.assertGreater(value, 150)
        self.assertLess(value, 250)

    def test_the_report_draws_the_pitch_as_a_chart(self):
        x, _ = turns()
        lines = [line for line in pick(x)["report"].splitlines() if "#" in line]
        self.assertGreaterEqual(len(lines), 2)
        self.assertTrue(all("Hz" in line and line.rstrip().endswith(" s") for line in lines))
        seconds = sum(float(line.rstrip().split()[-2]) for line in lines)
        self.assertAlmostEqual(seconds, 4.0, delta=0.4)
        longest = max(line.count("#") for line in lines)
        self.assertGreaterEqual(longest, 8)                    # 2 s of one voice: ten marks of 0.2 s, some in the next band
        self.assertLessEqual(longest, 50)

    def test_a_stretch_that_holds_both_sides_of_the_range_is_marked_mixed(self):
        glide_n = at(1.0)
        t = torch.arange(glide_n, dtype=torch.float64) / SR
        f = 150 * (240 / 150) ** (t / 1.0)                      # one unbroken sound sliding from 150 to 240 Hz
        phase = 2 * math.pi * torch.cumsum(f, 0) / SR
        glide = (0.2 * sum((1.0 / k) * torch.sin(k * phase) for k in range(1, 6)) / 2).float()
        x = join(quiet(0.5), glide, quiet(0.5))
        report = pick(x, pitch_low_hz=60.0, pitch_high_hz=190.0)["report"]
        self.assertIn("mixed", report)
        self.assertNotIn("mixed", pick(join(quiet(0.5), voice(LOW, 1.0), quiet(0.5)), **ONLY_LOW)["report"])

    def test_a_run_is_judged_by_its_middle_pitch_and_the_ends_of_the_range_count(self):
        slide = np.array([150.0] * 70 + [189.0, 238.0] + [300.0] * 28, dtype=np.float32)     # mostly 150, the rest far above
        (run,) = V.find_runs(slide, 60.0, 180.0)
        self.assertEqual((run["start"], run["end"], run["steps"], run["kind"]), (0, 100, 100, "picked"))
        self.assertEqual(run["hz"], 150.0)
        self.assertAlmostEqual(run["outside"], 0.30)
        flat = np.full(100, 200.0, dtype=np.float32)
        self.assertEqual(V.find_runs(flat, 60.0, 200.0)[0]["kind"], "picked")
        self.assertEqual(V.find_runs(flat, 200.0, 1000.0)[0]["kind"], "picked")
        self.assertEqual(V.find_runs(flat, 60.0, 199.0)[0]["kind"], "left")
        self.assertEqual(V.find_runs(flat, 201.0, 1000.0)[0]["kind"], "left")

    def test_runs_end_at_a_gap_or_a_jump_and_a_short_one_between_two_others_takes_their_kind(self):
        def kinds(hz, low=60.0, high=200.0):
            return [(r["start"], r["end"], r["kind"]) for r in V.find_runs(np.array(hz, dtype=np.float32), low, high)]

        self.assertEqual(kinds([120.0] * 50 + [240.0] * 12 + [120.0] * 50), [(0, 50, "picked"), (50, 62, "picked"), (62, 112, "picked")])
        self.assertEqual(kinds([120.0] * 50 + [240.0] * 35 + [120.0] * 50), [(0, 50, "picked"), (50, 85, "left"), (85, 135, "picked")])
        self.assertEqual(kinds([240.0] * 50 + [120.0] * 12 + [240.0] * 50), [(0, 50, "left"), (50, 62, "left"), (62, 112, "left")])
        # each short one is judged by what its neighbours were, not by what they have just become
        self.assertEqual(kinds([120.0] * 50 + [240.0] * 12 + [120.0] * 12 + [240.0] * 50),
                         [(0, 50, "picked"), (50, 62, "picked"), (62, 74, "left"), (74, 124, "left")])
        # a short one with silence around it is a voice of its own
        self.assertEqual(kinds([120.0] * 50 + [0.0] * 20 + [240.0] * 12 + [0.0] * 20 + [120.0] * 50),
                         [(0, 50, "picked"), (70, 82, "left"), (102, 152, "picked")])
        self.assertEqual(kinds([120.0] * 50 + [0.0] * 14 + [125.0] * 50), [(0, 114, "picked")])           # 0.14 s without pitch: one run
        self.assertEqual(kinds([120.0] * 50 + [0.0] * 15 + [125.0] * 50), [(0, 50, "picked"), (65, 115, "picked")])
        self.assertEqual(kinds([120.0] * 50 + [158.0] * 50), [(0, 100, "picked")])                        # 4.8 semitones: the same run
        self.assertEqual(kinds([120.0] * 50 + [162.0] * 50), [(0, 50, "picked"), (50, 100, "picked")])    # 5.2: another
        self.assertEqual(kinds([120.0] * 7), [])                                                          # 0.07 s is no run
        self.assertEqual(kinds([120.0] * 8), [(0, 8, "picked")])
        self.assertEqual(kinds([0.0] * 30), [])

    def test_settings_out_of_range_stop_with_the_name_of_the_input(self):
        x, _ = turns()
        for settings, name in (({"pitch_low_hz": 50.0}, "pitch_low_hz"), ({"pitch_high_hz": 1001.0}, "pitch_high_hz"),
                               ({"pitch_low_hz": float("nan")}, "pitch_low_hz"), ({"silence_db": 10.0}, "silence_db"),
                               ({"silence_db": 61.0}, "silence_db")):
            with self.assertRaises(ValueError) as caught:
                pick(x, **settings)
            self.assertIn(f"BFS Voice Pick: {name}", str(caught.exception))
            self.assertIn("must be between", str(caught.exception))
        for low, high in ((300.0, 300.0), (400.0, 200.0)):
            with self.assertRaises(ValueError) as caught:
                pick(x, pitch_low_hz=low, pitch_high_hz=high)
            self.assertIn("pitch_low_hz", str(caught.exception))
            self.assertIn("must be below pitch_high_hz", str(caught.exception))

    def test_a_sound_that_holds_values_that_are_not_numbers_stops(self):
        x, _ = turns()
        x[100] = float("nan")
        with self.assertRaises(ValueError) as caught:
            pick(x)
        self.assertIn("not numbers", str(caught.exception))

    def test_the_sound_is_not_changed(self):
        x, _ = turns()
        before = x.clone()
        pick(x, **ONLY_LOW)
        self.assertTrue(torch.equal(x, before))


def audio(x, sr=SR, **extra):
    wave = x if x.dim() == 3 else (x[None] if x.dim() == 2 else x[None, None])
    return {"waveform": wave, "sample_rate": sr, **extra}


class PickNodeTest(unittest.TestCase):
    def test_the_inputs_their_order_defaults_and_ranges(self):
        node = V.BFSVoicePick
        req = node.INPUT_TYPES()["required"]
        self.assertEqual(list(req), ["audio", "pitch_low_hz", "pitch_high_hz", "silence_db"])
        self.assertEqual(list(node.INPUT_TYPES()), ["required"])
        self.assertEqual(req["audio"][0], "AUDIO")
        for name, default, step in (("pitch_low_hz", 60.0, 5.0), ("pitch_high_hz", 1000.0, 5.0), ("silence_db", 35.0, 1.0)):
            kind, opts = req[name]
            self.assertEqual(kind, "FLOAT", name)
            self.assertEqual(opts["default"], default, name)
            self.assertEqual((opts["min"], opts["max"]), V.PICK_LIMITS[name], name)
            self.assertEqual(opts["step"], step, name)
        self.assertEqual(V.PICK_LIMITS, {"pitch_low_hz": (60.0, 1000.0), "pitch_high_hz": (60.0, 1000.0), "silence_db": (20.0, 60.0)})
        for name, (_, opts) in req.items():
            self.assertGreater(len(opts["tooltip"]), 20, name)

    def test_the_outputs(self):
        node = V.BFSVoicePick
        self.assertEqual(node.RETURN_TYPES, ("AUDIO", "AUDIO", "BFS_VOICE_PICK", "STRING"))
        self.assertEqual(node.RETURN_NAMES, ("voice", "rest", "pick", "report"))
        self.assertEqual(len(node.OUTPUT_TOOLTIPS), 4)
        self.assertEqual(node.CATEGORY, "BFS/voice")
        self.assertTrue(node.DESCRIPTION)
        self.assertEqual(V.NODE_CLASS_MAPPINGS["BFSVoicePick"], node)
        self.assertEqual(V.NODE_DISPLAY_NAME_MAPPINGS["BFSVoicePick"], "BFS Voice Pick")
        self.assertEqual(list(inspect.signature(getattr(node, node.FUNCTION)).parameters), ["self", "audio", "pitch_low_hz", "pitch_high_hz", "silence_db"])

    def test_it_hands_on_the_two_sounds_the_pick_and_the_report(self):
        x, _ = turns()
        given = audio(torch.stack([x, x]), note="kept")
        voice_, rest, picked, report = V.BFSVoicePick().pick(given, 60.0, 200.0, 35.0)
        self.assertEqual(voice_["waveform"].shape, (1, 2, len(x)))
        self.assertEqual(rest["waveform"].shape, (1, 2, len(x)))
        self.assertEqual(voice_["sample_rate"], SR)
        self.assertEqual(voice_["note"], "kept")                     # what else the sound carries goes along
        self.assertLess(float((voice_["waveform"] + rest["waveform"] - given["waveform"]).abs().max()), 1e-6)
        self.assertEqual(picked["mask"].shape, (len(x),))
        outside = picked["mask"] == 0
        self.assertTrue(bool((voice_["waveform"][0][:, outside] == 0).all()))        # voice is the first output, rest the second
        self.assertGreater(float(rest["waveform"][0][:, outside].abs().max()), 0.1)
        self.assertIn("picked", report)
        self.assertIsInstance(report, str)
        self.assertTrue(torch.equal(given["waveform"], torch.stack([x, x])[None]))

    def test_a_sound_without_the_batch_dimension_is_taken_too(self):
        x, _ = turns()
        voice_, rest, picked, _ = V.BFSVoicePick().pick({"waveform": x[None], "sample_rate": SR}, 60.0, 200.0, 35.0)
        self.assertEqual(voice_["waveform"].shape, (1, 1, len(x)))

    def test_a_batch_of_two_sounds_stops(self):
        x, _ = turns()
        with self.assertRaises(ValueError) as caught:
            V.BFSVoicePick().pick(audio(torch.stack([x[None], x[None]])), 60.0, 1000.0, 35.0)
        self.assertIn("BFS Voice Pick takes one sound at a time; this is a batch of 2", str(caught.exception))

    def test_the_check_before_the_run_names_the_wrong_setting_and_lets_linked_values_pass(self):
        check = V.BFSVoicePick.VALIDATE_INPUTS
        self.assertEqual(list(inspect.signature(check).parameters), ["pitch_low_hz", "pitch_high_hz"])
        self.assertIs(check(pitch_low_hz=60.0, pitch_high_hz=1000.0), True)
        self.assertIs(check(pitch_low_hz=None, pitch_high_hz=None), True)
        self.assertIs(check(pitch_low_hz=None, pitch_high_hz=300.0), True)
        self.assertIn("pitch_low_hz", check(pitch_low_hz=20.0, pitch_high_hz=300.0))
        self.assertIn("pitch_high_hz", check(pitch_low_hz=100.0, pitch_high_hz=2000.0))
        self.assertIn("must be below pitch_high_hz", check(pitch_low_hz=300.0, pitch_high_hz=200.0))
        self.assertIn("must be between", check(pitch_low_hz="x", pitch_high_hz=200.0))

    def test_the_module_imports_only_the_standard_library_numpy_and_torch_at_the_top(self):
        tree = ast.parse((ROOT / "bfs_voice_convert.py").read_text(encoding="utf-8"))

        def outside_functions(nodes):                            # also what stands in a try, an if or a class at the top
            for node in nodes:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    yield node
                    yield from outside_functions(ast.iter_child_nodes(node))

        def imported(nodes):
            names = set()
            for node in nodes:
                if isinstance(node, ast.Import):
                    names |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, "no import from this pack")
                    names.add(node.module.split(".")[0])
            return names

        names = imported(outside_functions(tree.body))
        self.assertLessEqual(names - {"numpy", "torch", "__future__"}, set(sys.stdlib_module_names))
        self.assertIn("torch", names)
        inside = imported(ast.walk(tree)) - names                # and inside functions only what ComfyUI brings along
        self.assertLessEqual(inside - {"av", "torchaudio", "comfy", "folder_paths"}, set(sys.stdlib_module_names))

    def test_it_loads_and_picks_without_comfyui_and_without_pyav(self):
        blocked = ("av", "folder_paths", "comfy", "comfy.utils", "comfy.model_management", "librosa", "soundfile", "scipy")
        saved = {name: sys.modules.get(name, "absent") for name in blocked}
        try:
            for name in blocked:
                sys.modules[name] = None                         # importing it now fails
            mod = load_module("bfs_voice_convert_alone")
            x, _ = turns()
            r = mod.pick_voice(x[None], SR, pitch_low_hz=60.0, pitch_high_hz=200.0, silence_db=35.0)
            self.assertGreater(float(r["pick"]["mask"].sum()), SR)
        finally:
            for name, was in saved.items():
                if was == "absent":
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = was

    def test_the_node_hands_on_its_three_settings_as_they_were_set(self):
        x = join(quiet(0.5), voice(LOW, 1.0), quiet(1.0), voice(HIGH, 1.0, level=0.2 * 10 ** (-30 / 20)), quiet(1.0))    # the high voice 30 dB quieter
        names = ("pitch_low_hz", "pitch_high_hz", "silence_db")
        for settings, count in (((60.0, 1000.0, 25.0), 1), ((200.0, 1000.0, 45.0), 1), ((60.0, 1000.0, 45.0), 2)):
            direct = pick(x, **dict(zip(names, settings)))["pick"]["mask"]
            self.assertEqual(len(V.blocks((direct > 0).numpy())), count, settings)     # each of the three changes what is picked
            for wrap in (float, lambda v: [v], lambda v: (v,)):                          # as numbers, and in ComfyUI's lists and tuples
                with contextlib.redirect_stdout(io.StringIO()):
                    _, _, picked, _ = V.BFSVoicePick().pick(audio(x), *(wrap(v) for v in settings))
                self.assertTrue(torch.equal(picked["mask"], direct), (settings, wrap(0)))


# ================================================================ finding Applio and the voice; running it; the node

import contextlib
import io
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import wave as wave_file
from unittest import mock

REAL_CHECK = V._check_interrupt
_ALONE = [mock.patch.object(V, "_check_interrupt", lambda: None)]


def setUpModule():
    """No test here asks ComfyUI whether the run was cancelled: another test file may have left a stand-in of it behind."""
    for patch in _ALONE:
        patch.start()


def tearDownModule():
    for patch in _ALONE:
        patch.stop()


STAND_IN = r'''"""Stand-in for Applio's core.py: does what the file `mode` beside it says, and notes how it was called.

Like Applio (804d930) it cuts a sound that is longer than `maximum` seconds every `centre` seconds (the file `limits`
beside it; 30 32 without it), and every part comes back 0.01 s short at its end: Applio's worst case. Every run is
added to runs.jsonl; `nth:K:MODE` is MODE in the K-th run and ok in all others."""
import array, json, os, random, sys, time, wave

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
get = lambda name: args[args.index(name) + 1]
mode = open(os.path.join(here, "mode")).read().strip()
src, dst = get("--input-path"), get("--output-path")
with wave.open(src, "rb") as w:
    rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
    data = array.array("h", w.readframes(w.getnframes()))
seen = {"argv": sys.argv, "cwd": os.getcwd(), "rate": rate, "width": width, "channels": channels, "samples": len(data),
        "peak": max((abs(v) for v in data), default=0), "full": sum(1 for v in data if abs(v) >= 32760),
        "env": {k: os.environ.get(k) for k in ("UV_CONSTRAINT", "PIP_CONSTRAINT", "UV_OVERRIDE", "VIRTUAL_ENV", "HF_HUB_ENABLE_HF_TRANSFER",
                                               "PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "APPLIO_ROOT", "APPLIO_LOGS_DIR", "APPLIO_ANYTHING",
                                               "APPLIO_CONFIG_DIR", "PYTHONUNBUFFERED", "PYTHONIOENCODING", "PATH", "KEPT_FOR_THE_TEST")}}
json.dump(seen, open(os.path.join(here, "seen.json"), "w"))
runs = os.path.join(here, "runs.jsonl")
number = 1 + (len(open(runs).read().splitlines()) if os.path.exists(runs) else 0)
with open(runs, "a") as fh:
    fh.write(json.dumps({"number": number, "argv": sys.argv[1:], "rate": rate, "samples": len(data)}) + "\n")
if mode.startswith("nth:"):
    _, k, mode_k = mode.split(":", 2)
    mode = mode_k if int(k) == number else "ok"
limits = os.path.join(here, "limits")
centre, maximum = (float(v) for v in open(limits).read().split()) if os.path.exists(limits) else (30.0, 32.0)


def write(seconds_less=0.01, silent=False, scale=0.5, out_rate=48000):
    cuts = [0]
    if len(data) / rate > maximum - 0.01:                                                # Applio cuts the sound into parts
        cuts += [c for c in (int(k * centre * rate) for k in range(1, int(len(data) / (centre * rate)) + 1)) if c < len(data)]
    cuts.append(len(data))
    rnd = random.Random(7)
    out = array.array("h")
    for s, t in zip(cuts[:-1], cuts[1:]):
        less = seconds_less if t == len(data) else 0.01                                  # every part comes back short at its end
        n = max(0, int((t - s) * out_rate / rate) - int(less * out_rate))
        for i in range(n):
            v = data[s + min(t - s - 1, int(i * rate / out_rate))]
            out.append(0 if silent else (int(v * scale) if v else rnd.randint(-300, 300)))   # noise where the input is silent
    with wave.open(dst, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(out_rate); w.writeframes(out.tobytes())


print("Converting audio '%s'..." % src, flush=True)
if mode == "ok":
    write()
elif mode == "slow":
    time.sleep(1.5)
    write()
elif mode == "rate":
    write(out_rate=40000)
elif mode == "nothing":
    print("An error occurred during audio conversion: boom")
elif mode == "fail":
    print("Traceback (most recent call last):\n  File core.py\nRuntimeError: CUDA out of memory", file=sys.stderr, flush=True)
    sys.exit(1)
elif mode == "fail_with_file":
    write()
    sys.exit(3)
elif mode == "no_index":
    print("An error occurred reading the FAISS index: could not open")
    write()
elif mode == "no_index_early":
    print("An error occurred reading the FAISS index: could not open")
    for k in range(40):
        print("working on part", k)
    write()
elif mode == "no_index_then_a_bar":
    sys.stdout.write("An error occurred reading the FAISS index: boom\rnext 10%\n")
    sys.stdout.flush()
    write()
elif mode == "no_index_inside_a_line":
    print("12:00:01 | An error occurred reading the FAISS index: boom")
    write()
elif mode == "odd_letters":
    sys.stdout.flush()
    sys.stdout.buffer.write(b"caf\xe9 \xff\xfe done\n")
    sys.stdout.buffer.flush()
    write()
elif mode == "not_numbers":
    import struct
    n = int(len(data) * 48000 / rate)
    body = struct.pack("<%df" % n, *([float("nan")] * n))
    head = (b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, 48000, 48000 * 4, 4, 32)
            + b"data" + struct.pack("<I", len(body)))
    open(dst, "wb").write(head + body)
elif mode == "short":
    write(seconds_less=len(data) / rate / 2)
elif mode == "long":
    write(seconds_less=-0.1)                                                            # 0.1 s more than it was handed, at its end
elif mode == "silent":
    write(silent=True)
elif mode == "garbage":
    open(dst, "w").write("this is no sound")
elif mode == "talk":
    line = "x" * 99
    for _ in range(20000):
        print(line)
    print("the last line", flush=True)
    write()
elif mode == "hang":
    print("still working", flush=True)
    time.sleep(40)
print("File %s inferred successfully." % src, flush=True)
'''


class Applio:
    """A made-up Applio folder in a temp folder, with the stand-in as its core.py."""

    def __init__(self, test, voices=("anna",), epochs=(25, 100, 150), index=True, pitch_hz=330.0, python=True):
        self.root = tempfile.mkdtemp(prefix="bfs_voice_convert_test_")
        test.addCleanup(shutil.rmtree, self.root, True)
        self.folder = os.path.join(self.root, "applio")
        self.logs = os.path.join(self.folder, "logs")
        self.temp = os.path.join(self.root, "temp")
        os.makedirs(self.logs)
        os.makedirs(self.temp)
        with open(os.path.join(self.folder, "core.py"), "w", encoding="utf-8") as fh:
            fh.write(STAND_IN)
        if python:
            os.makedirs(os.path.join(self.folder, ".venv", "bin"))
            open(os.path.join(self.folder, ".venv", "bin", "python"), "w").close()
        for name in voices:
            self.add_voice(name, epochs, index, pitch_hz)
        self.mode("ok")

    def add_voice(self, name, epochs=(150,), index=True, pitch_hz=330.0):
        d = os.path.join(self.logs, name)
        os.makedirs(d, exist_ok=True)
        for e in epochs:
            open(os.path.join(d, f"{name}_{e}e_{e * 132}s.pth"), "w").close()
        for junk in ("G_2333333.pth", "D_2333333.pth", "config.json"):
            open(os.path.join(d, junk), "w").close()
        if index:
            open(os.path.join(d, f"{name}.index"), "w").close()
        if pitch_hz:
            os.makedirs(os.path.join(d, "f0_voiced"), exist_ok=True)
            for k in range(3):                                   # the pitch of three training pieces: half of each is without pitch
                values = np.concatenate([np.zeros(60), np.full(40 + k, pitch_hz), np.full(20, pitch_hz * (1.02 if k else 0.98))])
                np.save(os.path.join(d, "f0_voiced", f"0_{k}.wav.npy"), values)
        return d

    def mode(self, mode):
        with open(os.path.join(self.folder, "mode"), "w") as fh:
            fh.write(mode)
        for name in ("seen.json", "runs.jsonl"):
            path = os.path.join(self.folder, name)
            if os.path.exists(path):
                os.remove(path)

    def seen(self):
        path = os.path.join(self.folder, "seen.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def option(self, name):
        argv = self.seen()["argv"]
        return argv[argv.index(name) + 1]

    def left_in_temp(self):
        return sorted(os.listdir(self.temp))

    def runs(self):
        """Every run since the last mode(), in order: {"number", "argv", "rate", "samples"}."""
        path = os.path.join(self.folder, "runs.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def limits(self, centre, maximum):
        """Where the stand-in cuts like Applio: every `centre` seconds, a sound longer than `maximum` seconds."""
        with open(os.path.join(self.folder, "limits"), "w") as fh:
            fh.write(f"{centre} {maximum}")

    def call(self, x, sr=SR, name="call"):
        """Runs the stand-in by hand on x -> what it wrote, as 16-bit numbers, and its rate."""
        src, dst = os.path.join(self.root, f"{name}_in.wav"), os.path.join(self.root, f"{name}_out.wav")
        V.write_wav16(src, x, sr)
        subprocess.run([sys.executable, "core.py", "infer", "--input-path", src, "--output-path", dst], cwd=self.folder,
                       capture_output=True, check=True)
        if not os.path.exists(dst):
            return None, 0
        with wave_file.open(dst, "rb") as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int64), w.getframerate()


class WithApplio(unittest.TestCase):
    """Runs the stand-in with this Python, and keeps the temp files where the test can look."""

    def setUp(self):
        self.applio = Applio(self)
        patches = [mock.patch.object(V, "find_python", lambda folder: sys.executable),
                   mock.patch.object(V, "_temp_root", lambda: self.applio.temp),
                   mock.patch.object(V, "_free_memory", lambda: None),
                   mock.patch.dict(os.environ, {"BFS_APPLIO_FOLDER": self.applio.folder})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.out = io.StringIO()
        redirect = contextlib.redirect_stdout(self.out)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def found(self, **over):
        return V.find_voice(self.applio.folder, over.get("voice", ""), over.get("voice_file", ""), over.get("index_rate", 0.5))

    def convert(self, x, sr=SR, shift=0, index_rate=0.5, protect=0.33, max_seconds=60.0, **over):
        return V.convert_voice(x, sr, self.found(index_rate=index_rate, **over), shift=shift, index_rate=index_rate, protect=protect, max_seconds=max_seconds)


def message(test, call, *args, **kwargs):
    with test.assertRaises(ValueError) as caught:
        call(*args, **kwargs)
    return str(caught.exception)


def tone_with_clicks(seconds, sr=SR, times=(), hz=220.0, level=0.2):
    """A tone without any pause, with a click (one sample at 0.8) at each of `times` (seconds). The time is float32, as
    in the planner's model: the quietest 10 ms of the tone then fall anywhere, not always on the first of a pattern."""
    t = torch.arange(int(round(seconds * sr))) / sr
    x = (level * torch.sin(2 * math.pi * hz * t)).float()
    for s in times:
        x[int(round(s * sr))] = 0.8
    return x


def clicks_off_ms(out, rate_out, times, sr=SR, above=0.3):
    """How far each click came back from its place, in ms (negative: early); nan where none is found within 0.1 s."""
    off = []
    for s in times:
        want = int(round(s * sr)) / sr * rate_out
        a = max(0, int(want - 0.1 * rate_out))
        hit = np.flatnonzero(np.abs(np.asarray(out[a:int(want + 0.1 * rate_out)], dtype=np.float64)) > above)
        off.append(float("nan") if not len(hit) else (a + int(hit[0]) - want) / rate_out * 1000.0)
    return off


class StandInTest(WithApplio):
    """The stand-in for Applio itself: what it writes is what the other tests rely on."""

    def test_the_stand_in_writes_a_short_sound_as_it_always_did(self):
        x = join(quiet(0.2), voice(220, 1.0), quiet(0.2))
        got, rate = self.applio.call(x)
        data = (x * 32767.0).round().clamp(-32767, 32767).to(torch.int64).tolist()
        rnd = random.Random(7)
        n = int(len(data) * 48000 / SR) - 480
        want = [(int(v * 0.5) if v else rnd.randint(-300, 300)) for v in (data[min(len(data) - 1, int(i * SR / 48000))] for i in range(n))]
        self.assertEqual(rate, 48000)
        self.assertEqual(got.tolist(), want)

    def test_the_stand_in_cuts_a_long_sound_like_applio_and_every_part_comes_back_short(self):
        self.applio.limits(1, 1.2)
        times = (0.5, 1.5, 2.5, 3.2)
        got, rate = self.applio.call(tone_with_clicks(3.5, times=times))
        self.assertEqual(len(got), 3 * (48000 - 480) + (24000 - 480))
        self.assertEqual([round(v, 3) for v in clicks_off_ms(got / 32767, 48000, times)], [0.0, -10.0, -20.0, -30.0])
        self.applio.limits(30, 32)
        got, _ = self.applio.call(tone_with_clicks(3.5, times=times))
        self.assertEqual(len(got), 3 * 56000 - 480)                              # shorter than the limit: one part

    def test_the_stand_in_lists_every_run_and_one_run_can_fail(self):
        self.applio.mode("nth:2:nothing")
        x = voice(220, 0.5)
        outs = [self.applio.call(x, name=f"run{k}")[0] for k in range(3)]
        self.assertEqual([o is None for o in outs], [False, True, False])
        runs = self.applio.runs()
        self.assertEqual([r["number"] for r in runs], [1, 2, 3])
        self.assertEqual({(r["rate"], r["samples"]) for r in runs}, {(SR, len(x))})
        self.assertTrue(runs[1]["argv"][runs[1]["argv"].index("--input-path") + 1].endswith("run1_in.wav"))
        self.applio.mode("rate")
        self.assertEqual(self.applio.runs(), [])
        got, rate = self.applio.call(x)
        self.assertEqual((rate, len(got)), (40000, 20000 - 400))


class FindTest(unittest.TestCase):
    def test_the_python_of_the_install_is_found_in_both_places(self):
        a = Applio(self)
        self.assertEqual(V.find_python(a.folder), os.path.join(a.folder, ".venv", "bin", "python"))
        b = Applio(self, python=False)
        self.assertEqual(V.find_python(b.folder), "")
        os.makedirs(os.path.join(b.folder, ".venv", "Scripts"))
        open(os.path.join(b.folder, ".venv", "Scripts", "python.exe"), "w").close()
        self.assertEqual(V.find_python(b.folder), os.path.join(b.folder, ".venv", "Scripts", "python.exe"))

    def test_the_only_voice_and_its_longest_trained_file_are_taken(self):
        a = Applio(self, epochs=(25, 100, 150, 9))
        got = V.find_voice(a.folder, "", "", 0.5)
        d = os.path.join(a.logs, "anna")
        self.assertEqual(got["voice"], "anna")
        self.assertEqual(got["dir"], d)
        self.assertEqual(got["pth"], os.path.join(d, "anna_150e_19800s.pth"))          # by number: 150 after 25, 100 and 9
        self.assertEqual(got["index"], os.path.join(d, "anna.index"))
        self.assertEqual(got["python"], os.path.join(a.folder, ".venv", "bin", "python"))
        self.assertEqual(got["folder"], a.folder)
        self.assertEqual(V.find_voice(f'  "{a.folder}" ', " anna ", "", 0.5)["pth"], got["pth"])     # quotes and spaces around it go

    def test_among_files_of_one_epoch_the_one_with_more_steps_wins(self):
        a = Applio(self, epochs=(150,))
        open(os.path.join(a.logs, "anna", "anna_150e_99999s.pth"), "w").close()
        self.assertTrue(V.find_voice(a.folder, "", "", 0.5)["pth"].endswith("anna_150e_99999s.pth"))

    def test_training_state_files_are_never_taken_as_the_voice(self):
        a = Applio(self, epochs=())
        text = message(self, V.find_voice, a.folder, "anna", "", 0.5)
        self.assertIn("BFS Voice Convert: no voice file in", text)
        self.assertIn("anna_NNNe_NNNs.pth", text)
        self.assertIn("Has the training finished?", text)
        self.assertIn("G_2333333.pth is not in", message(self, V.find_voice, Applio(self).folder, "anna", "G_2333333.pth", 0.5).replace("'", ""))

    def test_a_typed_voice_file_is_taken_when_it_is_in_the_folder(self):
        a = Applio(self)
        self.assertTrue(V.find_voice(a.folder, "anna", "anna_25e_3300s.pth", 0.5)["pth"].endswith("anna_25e_3300s.pth"))
        text = message(self, V.find_voice, a.folder, "anna", "anna_30e_1s.pth", 0.5)
        self.assertIn("'anna_30e_1s.pth' is not in", text)
        self.assertIn("anna_150e_19800s.pth", text)                                    # what is there is listed
        self.assertNotIn("G_2333333", text)
        for name in ("../anna/anna_25e_3300s.pth", os.path.join(a.logs, "anna", "anna_25e_3300s.pth"), "sub/anna_25e_3300s.pth"):
            self.assertIn("is not in", message(self, V.find_voice, a.folder, "anna", name, 0.5), name)

    def test_every_missing_thing_is_named(self):
        a = Applio(self)
        empty = os.path.join(a.root, "empty")
        os.makedirs(empty)
        self.assertEqual(message(self, V.find_voice, empty, "", "", 0.5),
                         f"BFS Voice Convert: there is no Applio in '{empty}' (no core.py). Set the environment variable BFS_APPLIO_FOLDER "
                         "to the folder Applio is installed in, then start ComfyUI again.")
        self.assertIn("there is no Applio in ''", message(self, V.find_voice, "", "", "", 0.5))
        b = Applio(self, python=False)
        text = message(self, V.find_voice, b.folder, "", "", 0.5)
        self.assertIn("Applio's own Python was not found in", text)
        self.assertIn(".venv/bin/python and .venv/Scripts/python.exe", text)
        c = Applio(self, voices=())
        os.makedirs(os.path.join(c.logs, "mute"))                                      # Applio's own folders hold no voice
        self.assertIn(f"no trained voice in '{c.logs}'. Train one with Applio first.", message(self, V.find_voice, c.folder, "", "", 0.5))
        d = Applio(self, voices=("anna", "ben"))
        text = message(self, V.find_voice, d.folder, "", "", 0.5)
        self.assertIn("there are 2 voices in", text)
        self.assertIn("(anna, ben). Type one of them into voice.", text)
        text = message(self, V.find_voice, d.folder, "carl", "", 0.5)
        self.assertIn("the voice 'carl' is not in", text)
        self.assertIn("There: anna, ben.", text)
        self.assertEqual(V.find_voice(d.folder, "ben", "", 0.5)["voice"], "ben")
        for name in ("../logs/ben", "a/b", ".."):
            self.assertIn("is not in", message(self, V.find_voice, d.folder, name, "", 0.5), name)

    def test_the_index_is_needed_only_when_it_is_used(self):
        a = Applio(self, index=False)
        text = message(self, V.find_voice, a.folder, "", "", 0.5)
        self.assertIn("the voice 'anna' has no index file (anna.index) in", text)
        self.assertIn("set index_rate to 0 to convert without it", text)
        self.assertEqual(V.find_voice(a.folder, "", "", 0.0)["index"], "")
        open(os.path.join(a.logs, "anna", "added_anna_v2.index"), "w").close()         # the only index file there, under another name
        self.assertTrue(V.find_voice(a.folder, "", "", 0.5)["index"].endswith("added_anna_v2.index"))
        open(os.path.join(a.logs, "anna", "second.index"), "w").close()                # two: which one?
        self.assertIn("has no index file (anna.index)", message(self, V.find_voice, a.folder, "", "", 0.5))
        self.assertEqual(V.find_voice(Applio(self).folder, "", "", 0.0)["index"], "")  # there, but not used

    def test_the_word_trained_in_the_path_of_the_index_stops(self):
        a = Applio(self, voices=("my_trained_voice",))
        text = message(self, V.find_voice, a.folder, "", "", 0.5)
        self.assertIn("the path of the index file holds the word 'trained'", text)
        self.assertIn("Rename the folder or the voice.", text)
        self.assertEqual(V.find_voice(a.folder, "", "", 0.0)["voice"], "my_trained_voice")     # without the index it does not matter
        b = Applio(self, voices=())
        d = b.add_voice("anna", index=False)
        open(os.path.join(d, "added_trained.index"), "w").close()                # the word in the index's own name, and nowhere else
        self.assertIn("the path of the index file holds the word 'trained'", message(self, V.find_voice, b.folder, "", "", 0.5))
        self.assertEqual(V.find_voice(b.folder, "", "", 0.0)["index"], "")
        c = Applio(self)                                                         # the word in a folder above Applio, and nowhere else
        self.assertEqual(V.find_voice(c.folder, "", "", 0.5)["voice"], "anna")
        moved = os.path.join(c.root, "trained_voices", "applio")
        os.makedirs(os.path.dirname(moved))
        shutil.move(c.folder, moved)
        text = message(self, V.find_voice, moved, "", "", 0.5)
        self.assertIn("the path of the index file holds the word 'trained'", text)
        self.assertIn(os.path.join("trained_voices", "applio", "logs", "anna", "anna.index"), text)
        self.assertEqual(V.find_voice(moved, "", "", 0.0)["index"], "")
        b = Applio(self)
        os.rename(os.path.join(b.logs, "anna", "anna_150e_19800s.pth"), os.path.join(b.logs, "anna", "anna_150e_19800s.pth"))
        self.assertEqual(V.find_voice(b.folder, "", "", 0.5)["voice"], "anna")

    def test_the_environment_for_applio_is_cleaned(self):
        given = {"PATH": "/usr/bin", "HOME": "/root", "KEPT": "1", "UV_CONSTRAINT": "c", "PIP_CONSTRAINT": "c", "UV_OVERRIDE": "o", "VIRTUAL_ENV": "/venv/main",
                 "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/opt/ComfyUI", "PYTHONHOME": "/x", "LD_PRELOAD": "libtcmalloc.so",
                 "APPLIO_ROOT": "/a", "APPLIO_LOGS_DIR": "/b", "APPLIO_CODE_ROOT": "/c", "APPLIO_TERMINAL_LOG": "/d", "APPLIO_CONFIG_FILE": "/e",
                 "APPLIO_SOMETHING_NEW": "/f", "APPLIO_CONFIG_DIR": "/old"}
        before = dict(given)
        folder = os.path.join("some", "where", "applio")
        env = V.applio_env(given, folder)
        self.assertEqual(given, before)
        self.assertEqual(env, {"PATH": "/usr/bin", "HOME": "/root", "KEPT": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                               "APPLIO_CONFIG_DIR": os.path.join(os.path.abspath(os.path.join("some", "where")), "applio-config")})

    def test_the_pitch_of_the_new_voice_is_the_middle_of_its_training_clips(self):
        a = Applio(self, pitch_hz=300.0)
        d = os.path.join(a.logs, "anna")
        self.assertAlmostEqual(V.voice_pitch(d), 300.0, delta=0.5)                    # the zeros (no pitch) are not counted
        np.save(os.path.join(d, "f0_voiced", "9_9.wav.npy"), np.full(2000, 100.0))     # all files count, as one
        self.assertAlmostEqual(V.voice_pitch(d), 100.0, delta=0.5)
        b = Applio(self, pitch_hz=0)
        text = message(self, V.voice_pitch, os.path.join(b.logs, "anna"))
        self.assertIn("new_voice_hz is 0, and the pitch files of the voice's training clips are not in", text)
        self.assertIn("f0_voiced", text)
        self.assertIn("or choose pitch_shift 'semitones'", text)
        os.makedirs(os.path.join(b.logs, "anna", "f0_voiced"))
        np.save(os.path.join(b.logs, "anna", "f0_voiced", "0_0.wav.npy"), np.full(99, 200.0))      # too little to go by
        self.assertIn("are not in", message(self, V.voice_pitch, os.path.join(b.logs, "anna")))
        np.save(os.path.join(b.logs, "anna", "f0_voiced", "0_1.wav.npy"), np.full(500, 900.0).astype(object), allow_pickle=True)
        self.assertIn("are not in", message(self, V.voice_pitch, os.path.join(b.logs, "anna")))    # a pickle is never opened

    def test_the_shift_is_whole_semitones_towards_the_new_voice(self):
        self.assertEqual(V.shift_for(220.0, 220.0), (0, False))
        self.assertEqual(V.shift_for(220.0, 440.0), (12, False))
        self.assertEqual(V.shift_for(440.0, 220.0), (-12, False))
        self.assertEqual(V.shift_for(200.0, 300.0), (7, False))                        # 7.02
        self.assertEqual(V.shift_for(200.0, 291.0), (6, False))                        # 6.49
        self.assertEqual(V.shift_for(100.0, 900.0), (24, True))                        # 38: as far as Applio goes
        self.assertEqual(V.shift_for(900.0, 100.0), (-24, True))
        self.assertEqual(V.shift_for(100.0, 400.0), (24, False))


class RunTest(WithApplio):
    def test_applio_is_called_with_exactly_these_options_in_its_own_folder(self):
        a = self.applio
        wave, rate, lines, seconds = self.convert(voice(220, 1.0), shift=-5, index_rate=0.35, protect=0.2)
        seen = a.seen()
        d = os.path.join(a.logs, "anna")
        argv = seen["argv"]
        self.assertEqual(argv[0], "core.py")
        self.assertEqual(argv[1], "infer")
        src, dst = a.option("--input-path"), a.option("--output-path")
        self.assertEqual(argv[2:], ["--input-path", src, "--output-path", dst, "--pth-path", os.path.join(d, "anna_150e_19800s.pth"),
                                    "--index-path", os.path.join(d, "anna.index"), "--pitch", "-5", "--index-rate", "0.35",
                                    "--protect", "0.2", "--f0-method", "rmvpe", "--export-format", "WAV"])
        self.assertTrue(os.path.isabs(src) and os.path.isabs(dst))
        self.assertEqual(os.path.dirname(src), os.path.dirname(dst))
        self.assertTrue(os.path.basename(os.path.dirname(src)).startswith("bfs_voice_convert_"))
        self.assertEqual(os.path.dirname(os.path.dirname(src)), a.temp)
        self.assertEqual(os.path.normcase(seen["cwd"]), os.path.normcase(a.folder))
        self.assertEqual((seen["rate"], seen["width"], seen["channels"], seen["samples"]), (SR, 2, 1, SR))
        self.assertIn("inferred successfully", lines[-1])
        self.assertGreater(seconds, 0)

    def test_without_the_index_the_option_is_passed_empty(self):
        self.convert(voice(220, 0.5), index_rate=0.0)
        self.assertEqual(self.applio.option("--index-path"), "")
        self.assertEqual(self.applio.option("--index-rate"), "0")

    def test_applio_gets_the_cleaned_environment(self):
        dirty = {"UV_CONSTRAINT": "c", "PIP_CONSTRAINT": "c", "UV_OVERRIDE": "o", "VIRTUAL_ENV": "/venv/main", "HF_HUB_ENABLE_HF_TRANSFER": "1",
                 "PYTHONPATH": self.applio.root, "LD_PRELOAD": "", "APPLIO_ROOT": "/a", "APPLIO_LOGS_DIR": "/b", "APPLIO_ANYTHING": "/c", "KEPT_FOR_THE_TEST": "yes"}
        with mock.patch.dict(os.environ, dirty):
            self.convert(voice(220, 0.5))
        env = self.applio.seen()["env"]
        for name in ("UV_CONSTRAINT", "PIP_CONSTRAINT", "UV_OVERRIDE", "VIRTUAL_ENV", "HF_HUB_ENABLE_HF_TRANSFER", "PYTHONPATH", "LD_PRELOAD",
                     "APPLIO_ROOT", "APPLIO_LOGS_DIR", "APPLIO_ANYTHING"):
            self.assertIsNone(env[name], name)
        self.assertEqual(env["KEPT_FOR_THE_TEST"], "yes")
        self.assertTrue(env["PATH"])
        self.assertEqual(env["APPLIO_CONFIG_DIR"], os.path.join(self.applio.root, "applio-config"))
        self.assertEqual((env["PYTHONUNBUFFERED"], env["PYTHONIOENCODING"]), ("1", "utf-8"))

    def test_the_result_is_one_channel_at_applios_rate_and_exactly_as_long_as_the_input(self):
        for sr, seconds in ((16000, 1.0), (44100, 1.337), (48000, 0.5)):
            x = join(quiet(0.2, sr), voice(220, seconds, sr=sr), quiet(0.2, sr))
            wave, rate, _, _ = self.convert(x, sr=sr)
            self.assertEqual(rate, 48000)
            self.assertEqual(wave.shape, (int(round(len(x) * 48000 / sr)),), (sr, seconds))     # the stand-in wrote 0.01 s less
            self.assertEqual(wave.dtype, torch.float32)
            self.assertTrue(bool((wave[-400:] == 0).all()))                                    # made up with silence at the END
            middle = wave[int(0.3 * 48000):int((0.1 + seconds) * 48000)]
            self.assertAlmostEqual(float(middle.abs().max()), 0.1, delta=0.01)                 # the stand-in halves: it is its sound
            hz = pitched(V.track_pitch(wave, 48000))
            self.assertAlmostEqual(float(np.median(hz)) / 220, 1.0, delta=0.03)

    def test_every_failure_stops_with_its_message_and_applios_last_lines(self):
        x = voice(220, 1.0)
        for mode, want, line in (("nothing", "BFS Voice Convert: Applio wrote no sound (it ended with code 0 after", "An error occurred during audio conversion: boom"),
                                 ("fail", "BFS Voice Convert: Applio wrote no sound (it ended with code 1 after", "RuntimeError: CUDA out of memory"),
                                 ("fail_with_file", "BFS Voice Convert: Applio wrote no sound (it ended with code 3 after", "Converting audio"),
                                 ("no_index", "BFS Voice Convert: Applio could not read the index file and would have converted without it.", "An error occurred reading the FAISS index"),
                                 ("no_index_early", "BFS Voice Convert: Applio could not read the index file and would have converted without it.", "working on part 39"),
                                 ("short", "BFS Voice Convert: Applio wrote 0.5 s of sound for 1.0 s given.", "inferred successfully"),
                                 ("silent", "BFS Voice Convert: Applio wrote silence for speech.", "inferred successfully"),
                                 ("garbage", "BFS Voice Convert: Applio wrote no sound (it ended with code 0 after", "inferred successfully")):
            self.applio.mode(mode)
            text = message(self, self.convert, x)
            self.assertIn(want, text, mode)
            self.assertIn("Its last lines:\n", text, mode)
            self.assertIn(line, text.split("Its last lines:\n")[1], mode)
            self.assertEqual(self.applio.left_in_temp(), [], mode)                 # the temp files are gone after a failure too

    def test_what_an_earlier_run_wrote_cannot_pass_for_a_new_one(self):
        x = voice(220, 1.0)
        self.convert(x)
        first = os.path.dirname(self.applio.option("--output-path"))
        self.applio.mode("nothing")
        self.assertIn("wrote no sound", message(self, self.convert, x))
        self.assertNotEqual(os.path.dirname(self.applio.option("--output-path")), first)      # a folder of its own every time
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_the_temp_files_are_gone_after_a_good_run(self):
        self.convert(voice(220, 1.0))
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_a_program_that_prints_a_great_deal_still_ends(self):
        self.applio.mode("talk")
        start = time.perf_counter()
        wave, rate, lines, _ = self.convert(voice(220, 0.5), max_seconds=15.0)
        self.assertLess(time.perf_counter() - start, 14.0)
        self.assertEqual(len(lines), V.KEPT_LINES)
        self.assertIn("the last line", "\n".join(lines))
        self.assertIn("[BFSNodes] Voice Convert | the last line", self.out.getvalue())

    def run_hanging(self, **kwargs):
        """Runs the stand-in in its hanging mode; hands on what came out and the program."""
        self.applio.mode("hang")
        started = []
        real = V.subprocess.Popen

        def popen(*args, **kw):
            started.append(real(*args, **kw))
            return started[-1]

        self.addCleanup(lambda: [program.kill() for program in started if program.poll() is None])
        start = time.perf_counter()
        with mock.patch.object(V.subprocess, "Popen", popen):
            try:
                self.convert(voice(220, 0.5), **kwargs)
                outcome = None
            except BaseException as e:                                   # noqa: BLE001 - the test looks at whatever came out
                outcome = e
        return outcome, started[0], time.perf_counter() - start

    def test_a_conversion_that_takes_too_long_is_ended(self):
        outcome, program, took = self.run_hanging(max_seconds=2.0)
        self.assertIsInstance(outcome, ValueError)
        self.assertIn("BFS Voice Convert: stopped after", str(outcome))
        self.assertIn("(max_minutes). Applio was ended. Its last lines:\n", str(outcome))
        self.assertIn("still working", str(outcome))
        self.assertLess(took, 10.0)
        self.assertIsNotNone(program.poll())                             # the program is dead
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_cancelling_ends_applio_and_hands_on_comfyuis_own_interrupt(self):
        class Interrupted(BaseException):
            pass

        calls = []

        def check():
            calls.append(1)
            if len(calls) >= 3:
                raise Interrupted()

        with mock.patch.object(V, "_check_interrupt", check):
            outcome, program, took = self.run_hanging(max_seconds=60.0)
        self.assertIsInstance(outcome, Interrupted)
        self.assertLess(took, 10.0)
        self.assertIsNotNone(program.poll())
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_a_sound_above_full_scale_is_turned_down_before_it_is_written_not_clipped(self):
        x = 2.0 * torch.sin(2 * math.pi * 220 * torch.arange(SR) / SR)
        before = x.clone()
        self.convert(x)
        seen = self.applio.seen()
        self.assertGreater(seen["peak"], 32000)
        self.assertLess(seen["full"], 600)                               # clipped, two thirds of the 16000 samples would be at full scale
        self.assertTrue(torch.equal(x, before))
        self.convert(0.5 * x / 2.0)                                      # below full scale: written as it is
        self.assertAlmostEqual(self.applio.seen()["peak"] / 32767, 0.5, delta=0.01)

    def test_nothing_is_run_through_a_shell(self):
        calls = []
        real = V.subprocess.Popen

        def popen(*args, **kw):
            calls.append((args, kw))
            return real(*args, **kw)

        with mock.patch.object(V.subprocess, "Popen", popen):
            self.convert(voice(220, 0.5))
        (args, kw), = calls
        self.assertIsInstance(args[0], list)
        self.assertFalse(kw.get("shell", False))
        self.assertEqual(kw["stdin"], V.subprocess.DEVNULL)
        self.assertEqual(os.path.normcase(kw["cwd"]), os.path.normcase(self.applio.folder))

    def test_the_wav_for_applio_is_turned_down_above_full_scale_and_written_as_it_is_below_it(self):
        def written(x, rate):
            path = os.path.join(self.applio.root, "written.wav")
            V.write_wav16(path, x, rate)
            with wave_file.open(path, "rb") as w:
                return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int64), (w.getnchannels(), w.getsampwidth(), w.getframerate())

        t = torch.arange(SR) / SR
        loud = 2.0 * torch.sin(2 * math.pi * 220 * t) * (0.5 + 0.5 * t)                  # peak 2.0 near its end
        got, form = written(loud, SR)
        self.assertEqual(form, (1, 2, SR))
        self.assertEqual(int(np.abs(got).max()), 32767)
        want = (loud / loud.abs().max() * 32767.0).numpy()
        self.assertLessEqual(float(np.abs(got - want).max()), 1.0)                       # the shape kept, all of it scaled alike: not clipped
        softer = 0.5 * torch.sin(2 * math.pi * 220 * t)
        got, form = written(softer, 44100.0)
        self.assertEqual(form, (1, 2, 44100))
        self.assertLessEqual(float(np.abs(got - (softer * 32767.0).numpy()).max()), 0.5)  # under full scale: as it is, to the 16-bit step
        got, _ = written(torch.tensor([1.0, -1.0, 0.25, 0.0]), SR)
        self.assertEqual(got.tolist(), [32767, -32767, 8192, 0])                          # at full scale: as it is too

    def test_a_result_longer_than_what_was_handed_is_cut_at_its_end(self):
        times = (0.5, 1.5)
        x = tone_with_clicks(2.0, times=times)
        self.applio.mode("long")
        got, _ = self.applio.call(x)
        self.assertEqual(len(got), len(x) * 3 + int(0.1 * 48000))                       # the stand-in gives 0.1 s more, at its end
        out, rate, _, _ = self.convert(x)
        self.assertEqual(out.shape, (len(x) * 3,))
        off = clicks_off_ms(out, rate, times)
        self.assertTrue(all(abs(v) <= 1.0 for v in off), off)                            # what was there sits where it sat

    def test_the_result_is_as_long_as_the_input_to_the_nearest_sample_at_applios_rate(self):
        x = voice(220, 44106 / 44100, sr=44100)                                          # 48006.53 samples at 48 kHz
        self.assertEqual(len(x), 44106)
        out, rate, _, _ = self.convert(x, sr=44100)
        self.assertEqual((rate, len(out)), (48000, 48007))

    def test_silence_back_for_a_sound_that_is_itself_below_the_level_of_silence_is_no_failure(self):
        self.applio.mode("silent")
        x = voice(220, 1.0, level=1e-4)
        self.assertLess(float(x.double().pow(2).mean().sqrt()), V.SILENT)
        self.assertGreater(float(x.abs().max()), V.NOTHING)                               # not nothing: it is given to Applio
        out, rate, _, _ = self.convert(x)
        self.assertEqual((rate, len(out)), (48000, len(x) * 3))
        self.assertEqual(float(out.abs().max()), 0.0)
        self.assertIn("Applio wrote silence for speech.", message(self, self.convert, voice(220, 1.0, level=1e-3)))


class ConvertNodeTest(WithApplio):
    def node(self, x, sr=SR, **over):
        given = {"voice": "", "voice_file": "", "pitch_shift": "to the new voice", "new_voice_hz": 0.0,
                 "semitones": 0, "index_rate": 0.5, "protect": 0.33, "max_minutes": 10, **over}
        return V.BFSVoiceConvert().convert(audio(x, sr), **given)

    def test_the_inputs_their_order_defaults_and_ranges(self):
        node = V.BFSVoiceConvert
        req = node.INPUT_TYPES()["required"]
        self.assertEqual(list(node.INPUT_TYPES()), ["required"])
        self.assertEqual(list(req), ["audio", "voice", "voice_file", "pitch_shift", "new_voice_hz", "semitones", "index_rate", "protect", "max_minutes"])
        self.assertEqual(req["audio"][0], "AUDIO")
        self.assertEqual((req["voice"][0], req["voice"][1]["default"]), ("STRING", ""))
        self.assertEqual((req["voice_file"][0], req["voice_file"][1]["default"]), ("STRING", ""))
        self.assertEqual(req["pitch_shift"][0], ["to the new voice", "semitones"])
        self.assertEqual(req["pitch_shift"][1]["default"], "to the new voice")
        for name, kind, default, step in (("new_voice_hz", "FLOAT", 0.0, 1.0), ("semitones", "INT", 0, 1), ("index_rate", "FLOAT", 0.5, 0.05),
                                          ("protect", "FLOAT", 0.33, 0.01), ("max_minutes", "INT", 30, 1)):
            got, opts = req[name]
            self.assertEqual(got, kind, name)
            self.assertEqual(opts["default"], default, name)
            self.assertEqual((opts["min"], opts["max"]), V.CONVERT_LIMITS[name], name)
            self.assertEqual(opts.get("step", 1), step, name)
        self.assertEqual(V.CONVERT_LIMITS, {"new_voice_hz": (0.0, 1000.0), "semitones": (-24, 24), "index_rate": (0.0, 1.0), "protect": (0.0, 0.5), "max_minutes": (1, 180)})
        for name, (_, opts) in req.items():
            self.assertGreater(len(opts["tooltip"]), 20, name)

    def test_the_outputs(self):
        node = V.BFSVoiceConvert
        self.assertEqual(node.RETURN_TYPES, ("AUDIO", "STRING"))
        self.assertEqual(node.RETURN_NAMES, ("audio", "report"))
        self.assertEqual(len(node.OUTPUT_TOOLTIPS), 2)
        self.assertEqual(node.CATEGORY, "BFS/voice")
        self.assertEqual(V.NODE_CLASS_MAPPINGS["BFSVoiceConvert"], node)
        self.assertEqual(V.NODE_DISPLAY_NAME_MAPPINGS["BFSVoiceConvert"], "BFS Voice Convert")
        self.assertEqual(list(inspect.signature(getattr(node, node.FUNCTION)).parameters),
                         ["self", "audio", "voice", "voice_file", "pitch_shift", "new_voice_hz", "semitones", "index_rate", "protect", "max_minutes"])

    def test_the_speech_is_moved_to_the_pitch_of_the_new_voice(self):
        x = join(quiet(0.5), voice(220, 1.5), quiet(0.5))                  # the voice's training clips are at 330 Hz
        out, report = self.node(torch.stack([x, x]))
        self.assertEqual(self.applio.option("--pitch"), "7")
        self.assertEqual(out["waveform"].shape, (1, 1, len(x) * 3))
        self.assertEqual(out["sample_rate"], 48000)
        for part in ("anna_150e_19800s.pth", "anna.index", "330 Hz", "7 semitones up", "took "):
            self.assertIn(part, report)
        self.assertRegex(report, r"the speech is around 22[01] Hz")
        self.assertIn("from the voice's training clips", report)

    def test_a_typed_pitch_of_the_new_voice_wins_over_the_files(self):
        x = join(quiet(0.5), voice(220, 1.5), quiet(0.5))
        _, report = self.node(x, new_voice_hz=110.0)
        self.assertEqual(self.applio.option("--pitch"), "-12")
        self.assertIn("12 semitones down", report)
        self.assertIn("110 Hz", report)
        self.assertNotIn("training clips", report)
        self.applio.add_voice("ben", pitch_hz=0)                           # no pitch files: with a typed pitch they are not needed
        self.node(x, voice="ben", new_voice_hz=440.0)
        self.assertEqual(self.applio.option("--pitch"), "12")
        self.assertIn("new_voice_hz is 0, and the pitch files", message(self, self.node, x, voice="ben"))

    def test_semitones_passes_the_number_and_measures_nothing(self):
        x = join(quiet(0.5), voice(220, 1.5), quiet(0.5))
        for n in (-3, 0, 9):
            _, report = self.node(x, pitch_shift="semitones", semitones=n, new_voice_hz=440.0)
            self.assertEqual(self.applio.option("--pitch"), str(n))
        self.assertIn("9 semitones up (set by hand)", report)
        self.applio.add_voice("ben", pitch_hz=0)
        self.node(x, voice="ben", pitch_shift="semitones", semitones=2)     # and needs no pitch files

    def test_the_shift_is_measured_on_the_speech_not_on_the_silence_around_it(self):
        x = join(quiet(3.0), voice(165, 1.0), quiet(3.0))                  # 165 to 330: one octave
        self.node(x)
        self.assertEqual(self.applio.option("--pitch"), "12")

    def test_with_too_little_pitched_sound_nothing_is_shifted_and_the_report_says_so(self):
        x = join(quiet(0.5), voice(220, 0.2), hiss(1.0), quiet(0.5))
        _, report = self.node(x)
        self.assertEqual(self.applio.option("--pitch"), "0")
        self.assertIn("too little speech with a pitch to go by", report)

    def test_a_shift_beyond_two_octaves_is_limited_and_the_report_says_so(self):
        x = join(quiet(0.5), voice(100, 1.5), quiet(0.5))
        _, report = self.node(x, new_voice_hz=900.0)
        self.assertEqual(self.applio.option("--pitch"), "24")
        self.assertIn("limited to 24", report)

    def test_the_settings_reach_the_conversion_as_they_were_set(self):
        x = join(quiet(0.5), voice(220, 1.0), quiet(0.5))
        calls = []
        real = V.convert_voice

        def convert(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        with mock.patch.object(V, "convert_voice", convert):
            self.node(x, pitch_shift="semitones", semitones=-4, index_rate=0.15, protect=0.45, max_minutes=7, voice_file="anna_25e_3300s.pth")
        self.assertEqual(calls, [{"shift": -4, "index_rate": 0.15, "protect": 0.45, "max_seconds": 420.0}])
        self.assertEqual(self.applio.option("--index-rate"), "0.15")
        self.assertEqual(self.applio.option("--protect"), "0.45")
        self.assertTrue(self.applio.option("--pth-path").endswith("anna_25e_3300s.pth"))
        self.assertEqual(self.applio.seen()["samples"], len(x))               # one channel of the whole sound

    def test_two_channels_are_given_to_applio_as_their_average(self):
        x = join(quiet(0.5), voice(220, 1.0), quiet(0.5))
        self.node(torch.stack([x, -x]), pitch_shift="semitones")             # the two cancel out: nothing to convert
        self.assertIsNone(self.applio.seen())
        self.node(torch.stack([x, torch.zeros_like(x)]), pitch_shift="semitones")
        self.assertAlmostEqual(self.applio.seen()["peak"] / 32767, 0.1, delta=0.01)

    def test_silence_is_not_given_to_applio_at_all(self):
        for sr in (16000, 44100):
            out, report = self.node(torch.zeros(2, sr * 2), sr=sr)
            self.assertIsNone(self.applio.seen())
            self.assertEqual(out["waveform"].shape, (1, 1, sr * 2))
            self.assertEqual(out["sample_rate"], sr)
            self.assertEqual(float(out["waveform"].abs().max()), 0.0)
            self.assertIn("nothing to convert", report)

    def test_what_else_the_sound_carries_goes_along_and_the_input_is_not_changed(self):
        x = join(quiet(0.5), voice(220, 1.0), quiet(0.5))
        given = audio(x, note="kept")
        before = given["waveform"].clone()
        out, _ = V.BFSVoiceConvert().convert(given, "", "", "semitones", 0.0, 0, 0.5, 0.33, 10)
        self.assertEqual(out["note"], "kept")
        self.assertTrue(torch.equal(given["waveform"], before))

    def test_settings_out_of_range_stop_with_the_name_of_the_input(self):
        x = voice(220, 1.0)
        for over, name in (({"new_voice_hz": 1001.0}, "new_voice_hz"), ({"semitones": 25}, "semitones"), ({"index_rate": 1.5}, "index_rate"),
                           ({"protect": 0.6}, "protect"), ({"max_minutes": 0}, "max_minutes"), ({"index_rate": float("nan")}, "index_rate")):
            text = message(self, self.node, x, **over)
            self.assertIn(f"BFS Voice Convert: {name}", text)
            self.assertIn("must be between", text)
        self.assertIn("pitch_shift must be 'to the new voice' or 'semitones'", message(self, self.node, x, pitch_shift="up"))
        self.assertIsNone(self.applio.seen())
        self.assertIn("takes one sound at a time; this is a batch of 2", message(self, self.node, torch.stack([x[None], x[None]])))

    def test_the_check_before_the_run_says_what_is_missing(self):
        check = V.BFSVoiceConvert.VALIDATE_INPUTS
        self.assertEqual(list(inspect.signature(check).parameters), ["voice", "voice_file", "index_rate"])
        a = self.applio
        self.assertIs(check(voice="", voice_file="", index_rate=0.5), True)
        self.assertIs(check(voice=None, voice_file=None, index_rate=None), True)                           # linked: known only when it runs
        self.assertIs(check(voice=None, voice_file="", index_rate=0.5), True)
        self.assertIn("the voice 'carl' is not in", check(voice="carl", voice_file="", index_rate=0.5))
        with mock.patch.dict(os.environ, {"BFS_APPLIO_FOLDER": os.path.join(a.root, "nowhere")}):
            self.assertIn("there is no Applio in", check(voice="", voice_file="", index_rate=0.5))
        self.assertIn("index_rate (2) must be between 0 and 1", check(voice="", voice_file="", index_rate=2))
        self.assertIn("index_rate", check(voice=None, voice_file=None, index_rate=-0.1))

    def test_a_voice_trained_further_under_the_same_name_is_converted_anew(self):
        changed = V.BFSVoiceConvert.IS_CHANGED
        a = self.applio
        args = {"audio": None, "voice": "", "voice_file": "", "pitch_shift": "semitones", "new_voice_hz": 0.0, "semitones": 0,
                "index_rate": 0.5, "protect": 0.33, "max_minutes": 10}
        first = changed(**args)
        self.assertEqual(changed(**args), first)
        pth = os.path.join(a.logs, "anna", "anna_150e_19800s.pth")
        was = os.stat(pth)
        os.utime(pth, ns=(was.st_atime_ns, was.st_mtime_ns + 2_000_000_000))      # trained further: the same size, written later
        later = changed(**args)
        self.assertNotEqual(later, first)
        with open(pth, "w") as fh:
            fh.write("another file")
        os.utime(pth, ns=(was.st_atime_ns, was.st_mtime_ns + 2_000_000_000))      # another size at the same time
        second = changed(**args)
        self.assertNotEqual(second, later)
        with mock.patch.object(V.os, "stat", side_effect=FileNotFoundError("gone")):     # a file that goes while it is looked at
            self.assertIsInstance(changed(**args), str)
        with open(os.path.join(a.logs, "anna", "anna.index"), "w") as fh:
            fh.write("a new index")
        self.assertNotEqual(changed(**args), second)
        open(os.path.join(a.logs, "anna", "anna_175e_23100s.pth"), "w").close()        # or a file trained longer appears
        self.assertNotEqual(changed(**args), changed(**{**args, "voice_file": "anna_150e_19800s.pth"}))
        with mock.patch.dict(os.environ, {"BFS_APPLIO_FOLDER": os.path.join(a.root, "nowhere")}):
            self.assertIsInstance(changed(**args), str)                                # nothing there: the run itself says so

    def test_the_report_says_how_many_pieces_there_were_and_where_it_cut_inside_sound(self):
        LongRunTest.small(self)
        x = tone_with_clicks(10.0)
        pieces = V.plan_pieces(x, SR)
        _, report = self.node(x)
        n = len(self.applio.runs())
        self.assertEqual(n, len(pieces))
        self.assertGreater(n, 3)
        self.assertIn(f"Converted 10.0 s of sound in {n} pieces, each in a run of Applio of its own; it took ", report)
        cuts = [V.stamp(b / SR) for (_, b), (a, _) in zip(pieces[:-1], pieces[1:]) if a == b]
        self.assertEqual(len(cuts), n - 1)
        self.assertIn(f"Cut where there was no silence of more than 0.2 s: at {', '.join(cuts)}.", report)
        self.assertNotIn("of silence were not given to Applio", report)
        self.applio.mode("ok")
        _, report = self.node(three_bursts())
        self.assertIn("Converted 8.0 s of sound in 3 pieces, each in a run of Applio of its own; it took ", report)
        self.assertIn("1.6 s of silence were not given to Applio and are silent in the result.", report)
        self.assertNotIn("Cut where there was no silence", report)
        self.assertEqual(len(self.applio.runs()), 3)
        self.applio.mode("ok")
        _, report = self.node(join(quiet(0.5), voice(220, 1.0), quiet(0.5)))
        self.assertRegex(report.splitlines()[-1], r"^Converted 2\.0 s of sound; it took \d+\.\d s\.$")      # one piece: as it always was

    def test_the_shift_is_one_number_for_all_pieces(self):
        LongRunTest.small(self)
        x = join(voice(220, 7.0), voice(440, 3.0))                         # the middle of it: 220 Hz; the voice is at 330
        self.node(x)
        runs = self.applio.runs()
        self.assertGreater(len(runs), 2)
        self.assertEqual([r["argv"][r["argv"].index("--pitch") + 1] for r in runs], ["7"] * len(runs))

    def test_no_input_of_the_node_says_where_the_program_is(self):
        node = V.BFSVoiceConvert
        types = node.INPUT_TYPES()
        self.assertEqual(list(types), ["required"])
        self.assertEqual(list(types["required"]), ["audio", "voice", "voice_file", "pitch_shift", "new_voice_hz", "semitones", "index_rate", "protect", "max_minutes"])
        for call in (node.convert, node.VALIDATE_INPUTS, node.IS_CHANGED):
            self.assertNotIn("applio_folder", inspect.signature(call).parameters, call.__name__)
        for name, spec in types["required"].items():
            if spec[0] == "STRING":
                self.assertFalse(any(c in str(spec[1].get("default", "")) for c in "/\\"), name)

    def write_model_info(self, text):
        with open(os.path.join(self.applio.logs, "anna", "model_info.json"), "w", encoding="utf-8") as fh:
            fh.write(text)

    def test_a_voice_trained_with_another_of_applios_embedders_is_converted_with_it(self):
        x = join(quiet(0.3), voice(220, 1.0), quiet(0.3))
        self.write_model_info(json.dumps({"embedder_model": "spin"}))
        _, report = self.node(x)
        self.assertEqual(self.applio.seen()["argv"][-2:], ["--embedder-model", "spin"])
        self.assertTrue(report.splitlines()[0].endswith(", embedder spin."), report)
        self.assertEqual(self.applio.seen()["argv"][1:-2].count("--export-format"), 1)
        for text in (json.dumps({"embedder_model": "contentvec"}), None, "this is no JSON {", json.dumps(["spin"])):
            path = os.path.join(self.applio.logs, "anna", "model_info.json")
            if text is None:
                os.remove(path)
            else:
                self.write_model_info(text)
            _, report = self.node(x)
            self.assertNotIn("--embedder-model", self.applio.seen()["argv"], text)
            self.assertEqual(self.applio.seen()["argv"][-2:], ["--export-format", "WAV"], text)
            self.assertNotIn("embedder", report, text)

    def test_a_voice_trained_with_an_embedder_of_its_own_stops(self):
        self.write_model_info(json.dumps({"embedder_model": "/models/mine"}))
        d = os.path.join(self.applio.logs, "anna")
        text = message(self, self.node, join(quiet(0.3), voice(220, 1.0), quiet(0.3)))
        self.assertEqual(text, f"BFS Voice Convert: the voice 'anna' was trained with an embedder of its own ('/models/mine', says model_info.json in '{d}'). "
                               "The node can pass on only Applio's own embedders (spin, spin-v2, chinese-hubert-base, japanese-hubert-base, "
                               "korean-hubert-base). Convert with this voice in Applio itself.")
        self.assertIsNone(self.applio.seen())
        self.assertEqual(V.EMBEDDERS, ("spin", "spin-v2", "chinese-hubert-base", "japanese-hubert-base", "korean-hubert-base"))


# ================================================================ joining

def resampled(x, sr, to):
    import torchaudio
    return x if sr == to else torchaudio.functional.resample(x[None], sr, to)[0]


def db(x):
    return 20 * math.log10(float(x.double().pow(2).mean().sqrt()) + 1e-12)


class Scene:
    """A voice track with two voices, the lower one picked, a background, and what a converter would hand back:
    the picked voice an octave... no, the picked voice itself at another rate and level, with noise where it was silent."""

    def __init__(self, sr=SR, converted_sr=48000, level=0.37, channels=1, settings=ONLY_LOW):
        x, self.cores = turns()
        x = resampled(x, SR, sr)
        self.sr, self.n = sr, len(x)
        self.vocals = x[None].repeat(channels, 1) * (torch.tensor([1.0, 0.6])[:channels, None])
        r = V.pick_voice(self.vocals, sr, silence_db=35.0, **{**ALL, **settings})
        self.voice, self.rest, self.pick = r["voice"], r["rest"], r["pick"]
        self.background = (0.02 * torch.randn(self.n, generator=torch.Generator().manual_seed(5)))[None]
        mono = self.voice.mean(0)
        conv = resampled(mono, sr, converted_sr) * level / 0.2
        noise = 0.01 * torch.randn(len(conv), generator=torch.Generator().manual_seed(6))
        self.converted = torch.where(conv.abs() > 0, conv, noise)             # noise where the picked voice is silent, as Applio gives
        self.converted_sr = converted_sr

    def join(self, **over):
        given = {"converted": self.converted, "rate": self.converted_sr, "pick": self.pick, "rest": self.rest, "rest_rate": self.sr,
                 "background": self.background, "background_rate": self.sr, "voice_gain_db": 0.0, "background_gain_db": 0.0, **over}
        return V.join_voice(**given)

    def new_voice(self, out):
        """What was added to rest and background: the new voice as it sits in the result."""
        return out - self.rest - self.background


class JoinTest(unittest.TestCase):
    def test_with_nothing_picked_the_result_is_rest_and_background_exactly(self):
        s = Scene(settings={"pitch_low_hz": 600.0, "pitch_high_hz": 1000.0})
        self.assertEqual(float(s.pick["mask"].sum()), 0.0)
        out, report = s.join()
        self.assertTrue(torch.equal(out, s.rest + s.background))
        self.assertIn("Nothing was picked", report)
        out, _ = s.join(background=None, background_rate=None)
        self.assertTrue(torch.equal(out, s.rest))

    def test_outside_the_picked_stretches_the_result_is_the_original_exactly(self):
        for sr in (16000, 44100):
            s = Scene(sr=sr)
            out, _ = s.join()
            outside = s.pick["mask"] == 0
            self.assertGreater(int(outside.sum()), sr)
            self.assertTrue(torch.equal(out[:, outside], (s.rest + s.background)[:, outside]), sr)      # whatever the converter put there
            self.assertGreater(float(s.converted.abs()[: 1000].max()), 0.001)                           # and it did put noise there
            self.assertEqual(out.shape, s.rest.shape)
            self.assertEqual(out.dtype, torch.float32)

    def test_the_new_voice_is_as_loud_as_the_voice_it_replaces(self):
        for level in (0.37, 0.02):                                        # the converter hands it back louder, or much quieter
            s = Scene(level=level)
            on = s.pick["mask"] > 0.5
            out, report = s.join()
            self.assertAlmostEqual(db(s.new_voice(out)[0][on]), 20 * math.log10(s.pick["level"]), delta=0.1, msg=level)
            self.assertIn("turned down by" if level > 0.2 else "turned up by", report)
            louder, _ = s.join(voice_gain_db=6.0)
            self.assertAlmostEqual(db(s.new_voice(louder)[0][on]) - db(s.new_voice(out)[0][on]), 6.0, delta=0.01)
            quieter, _ = s.join(voice_gain_db=-12.0)
            self.assertAlmostEqual(db(s.new_voice(quieter)[0][on]) - db(s.new_voice(out)[0][on]), -12.0, delta=0.01)
            self.assertLess(float(s.new_voice(louder)[:, s.pick["mask"] == 0].abs().max()), 1e-6)     # and only there

    def test_a_converter_that_is_very_far_off_in_level_is_followed_only_so_far(self):
        s = Scene(level=0.0005)                                           # 52 dB too quiet
        on = s.pick["mask"] > 0.5
        out, report = s.join()
        self.assertIn("limited to 20 dB", report)
        self.assertAlmostEqual(db(s.new_voice(out)[0][on]) - db(resampled(s.converted, 48000, SR)[: s.n][on]), 20.0, delta=0.3)

    def test_the_new_voice_keeps_its_pitch_and_its_place_in_time_at_another_rate(self):
        for sr, converted_sr in ((44100, 48000), (16000, 48000), (48000, 40000), (44100, 44100)):
            s = Scene(sr=sr, converted_sr=converted_sr)
            out, _ = s.join()
            new = s.new_voice(out)[0]
            a, b = s.cores[LOW][0]
            hz = pitched(V.track_pitch(new[at(a, sr):at(b, sr)], sr))
            self.assertAlmostEqual(float(np.median(hz)) / LOW, 1.0, delta=0.02, msg=(sr, converted_sr))
            click = torch.zeros_like(s.converted)
            where = (a + b) / 2
            click[int(round(where * converted_sr))] = 1.0
            out, _ = s.join(converted=s.converted * 0 + click + 1e-3 * torch.sign(s.converted))
            got = int(s.new_voice(out)[0].abs().argmax()) / sr
            self.assertAlmostEqual(got, where, delta=0.001, msg=(sr, converted_sr))

    def test_a_little_short_is_made_up_at_the_end_and_much_too_short_stops(self):
        s = Scene()
        full, _ = s.join()
        short, _ = s.join(converted=s.converted[: -int(0.02 * 48000)])
        self.assertEqual(short.shape, full.shape)
        early = slice(0, s.n - at(0.5))
        self.assertLess(float((short[:, early] - full[:, early]).abs().max()), 1e-4)      # what is there sits where it sat
        longer, _ = s.join(converted=torch.cat([s.converted, torch.zeros(int(0.05 * 48000))]))
        self.assertLess(float((longer[:, early] - full[:, early]).abs().max()), 1e-4)
        text = message(self, s.join, converted=s.converted[: -48000])
        self.assertIn("BFS Voice Join: converted is 5.50 s long and rest 6.50 s", text)
        self.assertIn("not the same sound", text)
        text = message(self, s.join, background=s.background[:, : -SR])
        self.assertIn("BFS Voice Join: background is 5.50 s long and rest 6.50 s", text)

    def test_a_pick_from_another_sound_stops(self):
        s = Scene()
        other = Scene(sr=44100)
        text = message(self, s.join, pick=other.pick)
        self.assertIn("BFS Voice Join: pick and rest are not from the same BFS Voice Pick", text)
        self.assertIn(f"{other.n} samples at 44100 Hz and {s.n} samples at 16000 Hz", text)
        shorter = {**s.pick, "mask": s.pick["mask"][:-1]}
        self.assertIn("not from the same BFS Voice Pick", message(self, s.join, pick=shorter))
        self.assertIn("not from the same BFS Voice Pick", message(self, s.join, pick={**s.pick, "sample_rate": 8000}))
        self.assertIn("pick must come from BFS Voice Pick", message(self, s.join, pick={"mask": s.pick["mask"]}))
        self.assertIn("pick must come from BFS Voice Pick", message(self, s.join, pick="pick"))

    def test_the_background_gain_changes_the_background_and_nothing_else(self):
        s = Scene()
        out, _ = s.join()
        half, _ = s.join(background_gain_db=-6.0)
        factor = 10 ** (-6 / 20)
        self.assertLess(float((half - (s.rest + factor * s.background + s.new_voice(out))).abs().max()), 1e-6)
        off, _ = s.join(background_gain_db=-60.0)
        self.assertLess(float((off - (s.rest + s.new_voice(out))).abs().max()), 0.001 * float(s.background.abs().max()) + 1e-6)
        none, _ = s.join(background=None, background_rate=None)
        self.assertLess(float((none - (s.rest + s.new_voice(out))).abs().max()), 1e-6)

    def test_the_background_is_brought_to_the_rate_of_the_voice_track(self):
        s = Scene(sr=44100)
        tone_48k = 0.1 * torch.sin(2 * math.pi * 1000 * torch.arange(int(round(s.n * 48000 / 44100))) / 48000)[None]
        out, _ = s.join(background=tone_48k, background_rate=48000)
        outside = slice(at(0.05, 44100), at(0.35, 44100))                       # nothing picked there, and rest is silent
        want = 0.1 * torch.sin(2 * math.pi * 1000 * torch.arange(s.n) / 44100)
        self.assertLess(float((out[0, outside] - want[outside]).abs().max()), 0.005)

    def test_one_and_two_channels_go_together_and_the_new_voice_sits_in_the_middle(self):
        mono, stereo = Scene(channels=1), Scene(channels=2)
        bg2 = torch.cat([mono.background, -0.5 * mono.background])
        out, _ = mono.join(background=bg2)                                       # one-channel voice track, two-channel background
        self.assertEqual(out.shape, (2, mono.n))
        outside = mono.pick["mask"] == 0
        self.assertTrue(torch.equal(out[:, outside], (mono.rest.repeat(2, 1) + bg2)[:, outside]))
        new = out - mono.rest.repeat(2, 1) - bg2
        self.assertLess(float((new[0] - new[1]).abs().max()), 1e-6)
        self.assertGreater(float(new[0].abs().max()), 0.05)
        out, _ = stereo.join()                                                   # two-channel voice track, one-channel background
        self.assertEqual(out.shape, (2, stereo.n))
        new = out - stereo.rest - stereo.background.repeat(2, 1)
        self.assertLess(float((new[0] - new[1]).abs().max()), 1e-6)              # the same in both, whatever the old voice's place was
        outside = stereo.pick["mask"] == 0
        self.assertTrue(torch.equal(out[:, outside], (stereo.rest + stereo.background.repeat(2, 1))[:, outside]))
        other = 0.05 * torch.sin(2 * math.pi * 700 * torch.arange(len(stereo.converted)) / 48000)
        two, _ = stereo.join(converted=torch.stack([stereo.converted + other, stereo.converted - other]))
        self.assertLess(float((two - out).abs().max()), 1e-5)                    # a two-channel converter result is averaged

    def test_above_full_scale_the_whole_sound_is_turned_down_all_channels_alike(self):
        s = Scene(channels=2)
        loud = torch.cat([4.0 * s.background, 0.5 * s.background])               # only the first channel would go above full scale
        quiet_out, report = s.join()
        self.assertNotIn("full scale", report)
        self.assertLess(float(quiet_out.abs().max()), 1.0)
        out, report = s.join(background=loud, background_gain_db=6.0, voice_gain_db=12.0)
        self.assertAlmostEqual(float(out.abs().max()), 1.0, delta=1e-6)
        raw = s.rest + 10 ** (6 / 20) * loud + 10 ** (12 / 20) * s.new_voice(quiet_out)
        peak = float(raw.abs().max())
        self.assertGreater(peak, 1.1)
        self.assertLess(float((out - raw / peak).abs().max()), 1e-5)             # both channels by the same factor
        self.assertIn(f"turned down by {20 * math.log10(peak):.1f} dB to stay under full scale", report)

    def test_a_converted_sound_that_is_silent_where_the_voice_was_stops(self):
        s = Scene()
        text = message(self, s.join, converted=torch.zeros_like(s.converted))
        self.assertIn("BFS Voice Join: converted is silent where the voice was picked", text)
        other = Scene(settings=ONLY_HIGH)                                        # the converted sound of another pick: silent under this one
        clean = torch.where(other.voice.mean(0) != 0, 1.0, 0.0)
        text = message(self, s.join, converted=resampled(other.voice.mean(0) * clean, SR, 48000))
        self.assertIn("converted is silent where the voice was picked", text)

    def test_settings_out_of_range_and_sounds_that_are_not_numbers_stop(self):
        s = Scene()
        for over, name in (({"voice_gain_db": 13.0}, "voice_gain_db"), ({"voice_gain_db": float("nan")}, "voice_gain_db"),
                           ({"background_gain_db": 7.0}, "background_gain_db"), ({"background_gain_db": -61.0}, "background_gain_db")):
            text = message(self, s.join, **over)
            self.assertIn(f"BFS Voice Join: {name}", text)
            self.assertIn("must be between", text)
        bad = s.converted.clone()
        bad[100] = float("inf")
        self.assertIn("converted holds values that are not numbers", message(self, s.join, converted=bad))

    def test_no_input_is_changed(self):
        s = Scene(channels=2)
        before = [t.clone() for t in (s.converted, s.rest, s.background, s.pick["mask"])]
        s.join(background_gain_db=6.0, voice_gain_db=12.0, background=4.0 * s.background)
        for was, now in zip(before, (s.converted, s.rest, s.background, s.pick["mask"])):
            self.assertTrue(torch.equal(was, now))
        s = Scene(settings={"pitch_low_hz": 600.0, "pitch_high_hz": 1000.0})     # nothing picked, no background: the result is rest
        out, _ = s.join(background=None, background_rate=None)
        out.zero_()
        self.assertGreater(float(s.rest.abs().max()), 0.05)                      # and yet not rest's own memory


class JoinNodeTest(unittest.TestCase):
    def test_the_inputs_and_outputs(self):
        node = V.BFSVoiceJoin
        types = node.INPUT_TYPES()
        self.assertEqual(list(types), ["required", "optional"])
        req = types["required"]
        self.assertEqual(list(req), ["converted", "pick", "rest", "voice_gain_db", "background_gain_db"])
        self.assertEqual([req[k][0] for k in req], ["AUDIO", "BFS_VOICE_PICK", "AUDIO", "FLOAT", "FLOAT"])
        self.assertEqual(list(types["optional"]), ["background"])
        self.assertEqual(types["optional"]["background"][0], "AUDIO")
        for name, default in (("voice_gain_db", 0.0), ("background_gain_db", 0.0)):
            opts = req[name][1]
            self.assertEqual(opts["default"], default)
            self.assertEqual((opts["min"], opts["max"]), V.JOIN_LIMITS[name])
            self.assertEqual(opts["step"], 0.5)
        self.assertEqual(V.JOIN_LIMITS, {"voice_gain_db": (-12.0, 12.0), "background_gain_db": (-60.0, 6.0)})
        for group in types.values():
            for name, (_, opts) in group.items():
                self.assertGreater(len(opts["tooltip"]), 20, name)
        self.assertEqual(node.RETURN_TYPES, ("AUDIO", "STRING"))
        self.assertEqual(node.RETURN_NAMES, ("audio", "report"))
        self.assertEqual(len(node.OUTPUT_TOOLTIPS), 2)
        self.assertEqual(node.CATEGORY, "BFS/voice")
        self.assertEqual(V.NODE_CLASS_MAPPINGS["BFSVoiceJoin"], node)
        self.assertEqual(V.NODE_DISPLAY_NAME_MAPPINGS["BFSVoiceJoin"], "BFS Voice Join")
        self.assertEqual(list(inspect.signature(getattr(node, node.FUNCTION)).parameters),
                         ["self", "converted", "pick", "rest", "voice_gain_db", "background_gain_db", "background"])
        self.assertIsNone(inspect.signature(getattr(node, node.FUNCTION)).parameters["background"].default)
        self.assertFalse(hasattr(node, "VALIDATE_INPUTS"))                       # ComfyUI checks the two ranges itself

    def test_pick_convert_and_join_give_the_original_with_the_voice_replaced(self):
        s = Scene(sr=44100, channels=2)
        voice_, rest, picked, _ = V.BFSVoicePick().pick(audio(s.vocals, 44100), 60.0, 200.0, 35.0)
        converted = audio(-s.converted, 48000)                                   # turned over, to tell it from the old voice
        out, report = V.BFSVoiceJoin().join(converted, picked, {**rest, "note": "kept"}, 0.0, 0.0, audio(s.background, 44100))
        self.assertEqual(out["waveform"].shape, (1, 2, s.n))
        self.assertEqual(out["sample_rate"], 44100)
        self.assertEqual(out["note"], "kept")
        outside = picked["mask"] == 0
        want = s.vocals + s.background.repeat(2, 1)                              # voice track plus background: the original
        self.assertLess(float((out["waveform"][0] - want)[:, outside].abs().max()), 1e-6)
        inside = picked["mask"] > 0.5
        self.assertGreater(float((out["waveform"][0] - want)[:, inside].abs().max()), 0.05)
        self.assertIn("BFS Voice Join:", report)
        out, _ = V.BFSVoiceJoin().join(converted, picked, rest, 6.0, -12.0, audio(s.background, 44100))
        want, _ = V.join_voice(-s.converted, 48000, picked, rest["waveform"][0], 44100, s.background, 44100,
                               voice_gain_db=6.0, background_gain_db=-12.0)
        self.assertTrue(torch.equal(out["waveform"][0], want))                   # the two gains, the right way round
        out, _ = V.BFSVoiceJoin().join(converted, picked, rest, 0.0, 0.0)        # without a background
        self.assertLess(float((out["waveform"][0] - s.vocals)[:, outside].abs().max()), 1e-6)

    def test_a_batch_of_two_sounds_stops(self):
        s = Scene()
        two = audio(torch.stack([s.rest, s.rest]))
        text = message(self, V.BFSVoiceJoin().join, audio(s.converted, 48000), s.pick, two, 0.0, 0.0)
        self.assertIn("BFS Voice Join takes one sound at a time; this is a batch of 2", text)


# ================================================================ the pack: registration, version, docs

NODES = {"BFSVoicePick": "BFS Voice Pick", "BFSVoiceConvert": "BFS Voice Convert", "BFSVoiceJoin": "BFS Voice Join"}
DOCS = ROOT / "web" / "js" / "docs"


class RegistrationTest(unittest.TestCase):
    def test_registered_in_the_pack_with_a_guard(self):
        text = (ROOT / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .bfs_voice_convert import NODE_CLASS_MAPPINGS as VCONV_NODE_CLASS_MAPPINGS", text)
        self.assertIn("from .bfs_voice_convert import NODE_DISPLAY_NAME_MAPPINGS as VCONV_NODE_DISPLAY_NAME_MAPPINGS", text)
        self.assertIn('print(f"[BFSNodes] Voice conversion nodes not loaded: {_e!r}")', text)
        self.assertIn("VCONV_NODE_CLASS_MAPPINGS, VCONV_NODE_DISPLAY_NAME_MAPPINGS = {}, {}", text)
        self.assertEqual(text.count("**VCONV_NODE_CLASS_MAPPINGS,"), 1)
        self.assertEqual(text.count("**VCONV_NODE_DISPLAY_NAME_MAPPINGS,"), 1)
        before = text[:text.index("from .bfs_voice_convert import")]
        self.assertTrue(before.rstrip().endswith("try:"))
        block = text[text.index("from .bfs_voice_convert import"):text.index("VCONV_NODE_CLASS_MAPPINGS, VCONV_NODE_DISPLAY_NAME_MAPPINGS = {}, {}")]
        self.assertEqual(block.count("except Exception as _e:"), 1)              # the fallback belongs to this try
        self.assertNotIn("try:", block)

    def test_the_version(self):
        self.assertIn('version = "1.132.0"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_the_module_offers_exactly_these_nodes(self):
        self.assertEqual(set(V.NODE_CLASS_MAPPINGS), set(NODES))
        self.assertEqual(V.NODE_DISPLAY_NAME_MAPPINGS, NODES)
        for key, cls in V.NODE_CLASS_MAPPINGS.items():
            self.assertEqual(cls.__name__, key)
            self.assertEqual(cls.CATEGORY, "BFS/voice")
            self.assertTrue(callable(getattr(cls, cls.FUNCTION)))

    def test_no_new_package_is_asked_for(self):
        for name in ("requirements.txt", "pyproject.toml"):
            text = (ROOT / name).read_text(encoding="utf-8").lower()
            for package in ("applio", "rvc", "faiss"):
                self.assertNotIn(package, text, (name, package))

    def test_the_packs_requirements_do_not_grow_by_these_nodes(self):
        lines = [line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(lines, ["torch", "numpy", "Pillow", "safetensors", "librosa", "opencv-python", "scenedetect"])


class DocsTest(unittest.TestCase):
    def doc(self, key):
        return (DOCS / f"{key}.md").read_text(encoding="utf-8")

    def test_each_node_has_a_doc_that_names_every_input_and_output(self):
        for key, title in NODES.items():
            doc = self.doc(key)
            cls = V.NODE_CLASS_MAPPINGS[key]
            self.assertTrue(doc.startswith(f"# {title}\n"), key)
            for heading in ("## Inputs", "## Outputs", "## Good to know"):
                self.assertIn(heading, doc, (key, heading))
            types = cls.INPUT_TYPES()
            for name in [*types["required"], *types.get("optional", {}), *cls.RETURN_NAMES]:
                self.assertIn(f"| `{name}` |", doc, (key, name))

    def test_the_docs_give_the_defaults_the_nodes_have(self):
        for key in NODES:
            doc = self.doc(key)
            types = V.NODE_CLASS_MAPPINGS[key].INPUT_TYPES()
            for name, spec in {**types["required"], **types.get("optional", {})}.items():
                if len(spec) < 2 or "default" not in spec[1] or spec[1]["default"] == "":
                    continue
                default = spec[1]["default"]
                shown = f"{default:g}" if isinstance(default, (int, float)) else f"`{default}`"
                row = next(line for line in doc.splitlines() if line.startswith(f"| `{name}` |"))
                self.assertEqual(row.split("|")[2].strip(), shown, (key, name))

    def test_the_docs_say_what_matters(self):
        pick, convert, join = (self.doc(key) for key in NODES)
        for text in ("pitch_high_hz", "mixed", "two people talking at once", "BFS Voice Convert", "BFS Voice Join"):
            self.assertIn(text, pick)
        for text in ("core.py", ".venv", "logs", "f0_voiced", "804d930", "index_rate", "'trained'", "rmvpe", "Applio"):
            self.assertIn(text, convert)
        for text in ("full scale", "middle", "background_gain_db", "20 dB"):
            self.assertIn(text, join)

    def test_the_readme_names_the_three_and_links_their_docs(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("### BFS Voice Pick / BFS Voice Convert / BFS Voice Join (1.132.0)", readme)
        section = readme[readme.index("### BFS Voice Pick / BFS Voice Convert / BFS Voice Join (1.132.0)"):]
        for key in NODES:
            self.assertIn(f"[`web/js/docs/{key}.md`](web/js/docs/{key}.md)", section)
        for text in ("Applio", "804d930", "core.py", "Mel-Band RoFormer", "two people talking at once"):
            self.assertIn(text, section)
        self.assertLess(readme.index("### BFS Voice Tone (1.131.0)"), readme.index("### BFS Voice Pick / BFS Voice Convert / BFS Voice Join (1.132.0)"))

    def test_the_docs_say_where_applio_is_set_and_no_file_names_the_old_input(self):
        built_in = "/workspace/vc_test/applio"
        self.assertEqual(V.APPLIO_BUILT_IN, built_in)
        module = (ROOT / "bfs_voice_convert.py").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for name, text in (("module", module), ("README", readme), ("doc", self.doc("BFSVoiceConvert"))):
            self.assertIn("BFS_APPLIO_FOLDER", text, name)
        for path in [ROOT / "bfs_voice_convert.py", ROOT / "README.md", *(DOCS / f"{key}.md" for key in NODES)]:
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count("/workspace"), text.count(built_in), path.name)         # the only instance path is the built-in place
            if path.name != "bfs_voice_convert.py":
                self.assertNotIn("applio_folder", text, path.name)
        self.assertEqual(module.count("/workspace"), 1)
        tree = ast.parse(module)
        find = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "find_voice")
        self.assertEqual(find.args.args[0].arg, "applio_folder")
        self.assertEqual(module.count("applio_folder"), ast.get_source_segment(module, find).count("applio_folder"))   # nowhere but there

    def test_the_convert_doc_and_tooltips_say_how_a_long_sound_is_converted_and_what_stays_silent(self):
        convert = self.doc("BFSVoiceConvert")
        flat = " ".join(convert.split())                                                # the doc's lines are wrapped
        req = V.BFSVoiceConvert.INPUT_TYPES()["required"]
        audio_words = "The speech to convert, for example BFS Voice Pick's voice. Where it is silent the result can hold faint noise; BFS Voice Join takes that out again."
        minutes_words = "The whole conversion, all pieces of a long sound together, is stopped when it takes longer than this."
        self.assertEqual(req["audio"][1]["tooltip"], audio_words)
        self.assertEqual(req["max_minutes"][1]["tooltip"], minutes_words)
        self.assertTrue(V.BFSVoiceConvert.OUTPUT_TOOLTIPS[1].endswith(", and for a long sound into how many pieces it was cut."))
        row = lambda name: next(line for line in convert.splitlines() if line.startswith(f"| `{name}` |"))
        self.assertTrue(row("audio").endswith(f"| {audio_words.replace('voice.', '`voice`.')} |"), row("audio"))
        self.assertTrue(row("max_minutes").endswith(f"| {minutes_words} |"), row("max_minutes"))
        self.assertTrue(row("report").endswith(", and for a long sound into how many pieces it was cut. |"), row("report"))
        for words in ("The node runs Applio's command line as a separate program: once for a sound of up to 30 s, once for every piece of a longer one, and reads the sound files it writes.",
                      "**The embedder.** A voice sounds right only with the embedder it was trained with. Applio notes it in `model_info.json` in the voice's folder, and the node passes it on. "
                      "A voice trained with an embedder of your own stops the run. If the file is missing, cannot be read or names no embedder, Applio's usual embedder (contentvec) is used; "
                      "a voice trained with another one then sounds wrong.",
                      "Silence does not always stay silent. Applio turns silence into faint noise or a low held tone. BFS Voice Join takes it out again, because it lets the new voice through "
                      "only where the old one was picked; you hear it only when you play this node's `audio` by itself. Two things do stay silent: a sound that is silent altogether "
                      "(Applio is not run), and in a sound longer than 30 s the silence between two pieces (it is not given to Applio).",
                      "**Long sound.** Applio cuts a sound longer than about half a minute into parts by itself, and what follows such a cut can come back a hundredth of a second early, "
                      "which adds up over minutes. So the node cuts first: pieces of at most 30 s, at a silence where there is one, else at the quietest moment, and each piece is "
                      "converted alone and put back exactly where it was. The report says how many pieces there were and where it had to cut without a silence of more than 0.2 s; "
                      "listen there if something sounds wrong. Applio starts once for every piece and loads its models every time, so a long video takes a while: raise `max_minutes` "
                      "when the run stops for that.",
                      "**Where Applio is.** The node does not take the folder from the workflow, because a workflow you were given could then start any program on your machine. "
                      "It reads the environment variable `BFS_APPLIO_FOLDER` of ComfyUI. Set it to the folder Applio is installed in (the one with `core.py`) and start ComfyUI again. "
                      "On Linux and macOS, when it is not set, the node looks in `/workspace/vc_test/applio`. The report names the folder that was used."):
            self.assertIn(words, flat)
        self.assertNotIn("Silence in it stays silence", flat)
        self.assertNotIn("Silence in: Applio is not run, and silence of the same length comes out.", flat)
        self.assertNotIn("Silence in it stays silence", req["audio"][1]["tooltip"])

    def test_the_figures_the_docs_state_are_the_modules_own(self):
        join_doc, convert = (" ".join(self.doc(key).split()) for key in ("BFSVoiceJoin", "BFSVoiceConvert"))

        def figures(text, pattern):
            found = [float(v) for v in re.findall(pattern, text)]
            self.assertTrue(found, pattern)                                             # the sentence is there
            return set(found)

        self.assertEqual(figures(join_doc, r"by at most (\d+(?:\.\d+)?) dB up or down"), {V.LEVEL_GAIN_MAX_DB})
        self.assertEqual(figures(join_doc, r"\(up to (\d+(?:\.\d+)?) s\)"), {V.FIT_SLACK_S})
        self.assertEqual(figures(join_doc, r"(-\d+(?:\.\d+)?) is as good as off"), {V.JOIN_LIMITS["background_gain_db"][0]})
        self.assertEqual(figures(convert, r"\(under (\d+(?:\.\d+)?) s\)"), {V.MIN_PITCHED_S})
        self.assertEqual(figures(convert, r"(?:of up to|longer than|at most) (\d+(?:\.\d+)?) s\b"), {V.PIECE_MAX_S})
        self.assertEqual(len(re.findall(r"(?:of up to|longer than|at most) \d+(?:\.\d+)? s\b", convert)), 3)

    def test_the_module_says_what_it_holds(self):
        head = ast.get_docstring(ast.parse((ROOT / "bfs_voice_convert.py").read_text(encoding="utf-8")))
        for title in NODES.values():
            self.assertIn(title, head.splitlines()[0])           # the first line names every node

    def test_every_input_and_output_of_the_three_nodes_has_a_tooltip(self):
        for key in NODES:
            cls = V.NODE_CLASS_MAPPINGS[key]
            for group in cls.INPUT_TYPES().values():
                for name, spec in group.items():
                    self.assertGreater(len(spec[1].get("tooltip", "").strip()), 20, (key, name))
            self.assertEqual(len(cls.OUTPUT_TOOLTIPS), len(cls.RETURN_NAMES), key)
            for name, tip in zip(cls.RETURN_NAMES, cls.OUTPUT_TOOLTIPS):
                self.assertGreater(len(tip.strip()), 20, (key, name))

    def test_the_convert_doc_says_of_voice_and_protect_what_their_tooltips_say(self):
        req = V.BFSVoiceConvert.INPUT_TYPES()["required"]
        doc = self.doc("BFSVoiceConvert")
        for name in ("voice", "protect"):
            row = next(line for line in doc.splitlines() if line.startswith(f"| `{name}` |"))
            self.assertEqual(row.split("|")[3].strip().replace("`", ""), req[name][1]["tooltip"], name)
        self.assertTrue(req["protect"][1]["tooltip"].endswith(f" Lower protects more; {V.CONVERT_LIMITS['protect'][1]:g} switches it off."))

    def test_the_readme_says_the_built_in_place_is_for_linux_and_macos_only(self):
        flat = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
        self.assertIn("It looks for Applio in the folder set by the environment variable `BFS_APPLIO_FOLDER` (on Linux and macOS, when that is "
                      "not set, in `/workspace/vc_test/applio`), never in a folder named in the workflow.", flat)


# ================================================================ edges

class EdgeTest(unittest.TestCase):
    def test_times_in_the_report_never_show_sixty_seconds(self):
        for seconds, text in ((0.0, "00:00.0"), (59.94, "00:59.9"), (59.95, "01:00.0"), (59.99, "01:00.0"), (61.24, "01:01.2"),
                              (119.97, "02:00.0"), (3599.96, "60:00.0"), (-1.0, "00:00.0")):
            self.assertEqual(V.stamp(seconds), text, seconds)

    def test_an_empty_sound_at_any_rate_is_no_error(self):
        for sr in (16000, 44100, 48000):
            for shape in ((1, 2, 0), (1, 1, 0)):
                voice_, rest, picked, report = V.BFSVoicePick().pick(audio(torch.zeros(shape), sr), 60.0, 1000.0, 35.0)
                self.assertEqual(voice_["waveform"].shape, shape, sr)
                self.assertEqual(rest["waveform"].shape, shape, sr)
                self.assertEqual(picked["mask"].shape, (0,))
                self.assertIn("No speech with a pitch was found", report)
            self.assertEqual(len(V.track_pitch(torch.zeros(0), sr)), 0)
        empty = V.pick_voice(torch.zeros(2, 0), 44100)
        out, report = V.join_voice(torch.zeros(0), 48000, empty["pick"], empty["rest"], 44100, torch.zeros(2, 0), 48000)
        self.assertEqual(out.shape, (2, 0))
        self.assertIn("Nothing was picked", report)

    def test_a_sample_rate_that_is_no_rate_stops_with_a_message(self):
        for rate in (0, 0.4, -16000, float("nan"), float("inf"), None, "fast"):
            text = message(self, V.pick_voice, voice(220, 0.5), rate)
            self.assertIn("BFS Voice Pick: the audio has no usable sample rate", text, rate)
            text = message(self, V.track_pitch, voice(220, 0.5), rate)
            self.assertIn("the audio has no usable sample rate", text, rate)

    def test_a_batch_without_any_sound_stops_with_a_message(self):
        text = message(self, V.BFSVoicePick().pick, audio(torch.zeros(0, 1, 16000)), 60.0, 1000.0, 35.0)
        self.assertIn("BFS Voice Pick: the audio holds no sound (an empty batch).", text)

    def test_the_console_says_what_was_found_also_when_nothing_was(self):
        def said(x):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                V.BFSVoicePick().pick(audio(x), 60.0, 1000.0, 35.0)
            return out.getvalue()

        nothing = said(quiet(1.0))
        self.assertIn("[BFSNodes] Voice Pick: 1.0 s of sound. No speech with a pitch was found. Nothing is picked.", nothing)
        self.assertNotIn("raise silence_db", nothing)
        self.assertEqual(nothing.count("\n"), 1)
        found = said(join(quiet(0.3), voice(220, 1.0), quiet(0.3)))
        self.assertIn("[BFSNodes] Voice Pick: Picked: ", found)
        self.assertEqual(found.count("\n"), 1)


# ================================================================ what the picking promises, figure by figure

class PickFiguresTest(unittest.TestCase):
    def test_the_mask_begins_and_ends_on_the_sample_and_fades_as_a_raised_cosine(self):
        mask = V.make_mask([(1.0, 2.0)], 3 * SR, SR)
        self.assertEqual(float(mask[15999]), 0.0)
        self.assertGreater(float(mask[16000]), 0.0)
        self.assertGreater(float(mask[31999]), 0.0)
        self.assertEqual(float(mask[32000]), 0.0)
        n = int(0.020 * SR)
        for k in (0, n // 4, n // 2, 3 * n // 4, n - 1):
            want = 0.5 * (1 - math.cos(math.pi * (k + 0.5) / n))                 # slow at both ends, not a straight line
            self.assertAlmostEqual(float(mask[16000 + k]), want, delta=1e-6, msg=k)
            self.assertAlmostEqual(float(mask[32000 - 1 - k]), want, delta=1e-6, msg=k)
        self.assertAlmostEqual(float(mask[16000 + n // 4]), 0.1484, delta=0.002)   # a straight line would be at 0.25
        self.assertTrue(bool((mask[16000 + n:32000 - n] == 1.0).all()))

    def test_a_voice_between_two_pauses_gets_its_room_to_the_sample_at_any_rate(self):
        for sr in (16000, 44100):
            x = join(quiet(1.0, sr), voice(220, 1.0, sr), quiet(1.0, sr))
            mask = pick(x, sr)["pick"]["mask"]
            on = torch.nonzero(mask > 0).flatten()
            self.assertAlmostEqual(int(on[0]) / sr, 0.945, delta=0.0015, msg=sr)          # 0.05 s before the first step that sounds
            self.assertAlmostEqual((int(on[-1]) + 1) / sr, 2.105, delta=0.0015, msg=sr)   # 0.10 s after the last

    def test_pitch_and_level_are_taken_from_the_average_of_the_channels(self):
        one_side = join(quiet(0.5), voice(220, 1.0), quiet(0.5))
        x = torch.stack([torch.zeros_like(one_side), one_side])                  # the voice is in the second channel only
        r = pick(x)
        on = r["pick"]["mask"] > 0.5
        self.assertGreater(int(on.sum()), SR // 2)
        self.assertAlmostEqual(r["pick"]["middle_hz"] / 220, 1.0, delta=0.02)
        want = float(x.mean(0)[on].double().pow(2).mean().sqrt())
        self.assertGreater(want, 0.01)
        self.assertAlmostEqual(r["pick"]["level"], want, delta=1e-7)
        self.assertAlmostEqual(float(np.median(pitched(V.track_pitch(x, SR)))) / 220, 1.0, delta=0.02)

    def test_the_middle_pitch_is_the_median_not_the_mean(self):
        x = join(quiet(0.3), voice(120, 2.0), quiet(0.3), voice(330, 1.0), quiet(0.3))
        self.assertAlmostEqual(pick(x)["pick"]["middle_hz"] / 120, 1.0, delta=0.04)       # the mean would be near 190

    def test_the_first_lines_of_the_report_count_what_was_found_and_what_was_picked(self):
        x, _ = turns()
        r = pick(x, **ONLY_LOW)
        first, second = r["report"].splitlines()[:2]
        found = re.fullmatch(r"BFS Voice Pick: 6\.5 s of sound, speech with a pitch: (\d\.\d) s \(inside 60 to 200 Hz: (\d\.\d) s, outside: (\d\.\d) s\)\.", first)
        self.assertIsNotNone(found, first)
        voiced, inside, outside = (float(v) for v in found.groups())
        self.assertAlmostEqual(voiced, 4.0, delta=0.2)
        self.assertAlmostEqual(inside, 2.0, delta=0.1)
        self.assertAlmostEqual(outside, 2.0, delta=0.1)
        picked = re.match(r"Picked: (\d\.\d) s in (\d+) stretches, ", second)
        self.assertIsNotNone(picked, second)
        self.assertAlmostEqual(float(picked.group(1)), float((r["pick"]["mask"] > 0.5).sum()) / SR, delta=0.051)
        self.assertEqual(int(picked.group(2)), 2)
        self.assertLess(float(picked.group(1)), 3.0)                             # of 6.5 s of sound

    def test_times_past_a_minute_are_written_with_their_minutes(self):
        x = join(quiet(64.5), voice(220, 1.0), quiet(0.5))
        last = pick(x)["report"].splitlines()[-1]
        self.assertRegex(last, r"^01:04\.[456]-01:05\.[456]\s+2[12]\d Hz\s+picked$")

    def test_the_chart_names_the_right_bands_and_stops_at_fifty_marks(self):
        x, _ = turns()
        lines = pick(x, **ONLY_LOW)["report"].splitlines()
        start = next(k for k, line in enumerate(lines) if line.startswith("Pitch, in bands of two semitones (one mark is 0.2 s):"))
        chart = lines[start + 1:lines.index("", start)]
        self.assertEqual(len(chart), 10)                                         # two semitones each, from the band of 120 Hz to that of 330 Hz
        self.assertRegex(chart[0], r"^\s+110 to\s+123 Hz\s+#{9,10}\s+(1\.9|2\.0) s$")
        self.assertRegex(chart[-1], r"^\s+311 to\s+349 Hz\s+#{9,10}\s+(1\.9|2\.0) s$")
        for line in chart[2:-1]:
            self.assertNotIn("#", line)
        long = join(quiet(0.3), voice(220, 30.0), quiet(0.3))
        marked = [line for line in pick(long)["report"].splitlines() if "#" in line]
        self.assertEqual([line.count("#") for line in marked], [50, 50])         # 15 s each would be 75 marks
        self.assertRegex(marked[0], r"^\s+196 to\s+220 Hz\s+#{50}\s+1[45]\.\d s$")

    def test_sound_without_pitch_is_listed_with_what_was_done_with_it(self):
        x = join(quiet(0.3), voice(220, 1.0), hiss(0.2), quiet(1.0), hiss(0.5), quiet(0.5))
        r = pick(x)
        listed = r["report"].split("Stretches (start-end, middle pitch):\n")[1].splitlines()
        self.assertEqual(len(listed), 3)
        self.assertRegex(listed[0], r"^00:00\.[234]-00:01\.[234]\s+2[12]\d Hz\s+picked$")
        self.assertRegex(listed[1], r"^00:01\.[234]-00:01\.[456]\s+no pitch, taken with its neighbours$")
        self.assertRegex(listed[2], r"^00:02\.[456]-00:0(2\.9|3\.0|3\.1)\s+no pitch, left$")
        self.assertEqual([entry[3] for entry in r["pick"]["stretches"]], ["picked", "no pitch, taken with its neighbours", "no pitch, left"])
        short = join(quiet(0.3), voice(220, 1.0), quiet(1.0), hiss(0.1), quiet(0.5))       # 0.1 s of it is not worth a line
        self.assertEqual(len(pick(short)["report"].split("Stretches (start-end, middle pitch):\n")[1].splitlines()), 1)

    def test_a_stretch_is_marked_mixed_from_a_quarter_to_three_quarters_outside_the_range(self):
        def line(first_hz, first_s, second_hz, second_s):
            x = join(quiet(0.3), voice(first_hz, first_s), voice(second_hz, second_s), quiet(0.3))
            return pick(x, pitch_high_hz=235.0)["report"].splitlines()[-1]

        self.assertRegex(line(220, 0.9, 250, 0.1), r"Hz\s+picked$")
        self.assertRegex(line(220, 0.8, 250, 0.2), r"Hz\s+picked$")
        self.assertRegex(line(220, 0.7, 250, 0.3), r"Hz\s+picked  mixed: part of it is outside the range$")
        self.assertRegex(line(250, 0.7, 220, 0.3), r"Hz\s+left  mixed: part of it is outside the range$")
        self.assertRegex(line(250, 0.8, 220, 0.2), r"Hz\s+left$")               # more than three quarters outside: simply the other voice

    def test_one_stretch_is_called_a_stretch(self):
        one_line = pick(join(quiet(0.3), voice(220, 1.0), quiet(0.3)))["report"].splitlines()[1]
        self.assertRegex(one_line, r"^Picked: 1\.\d s in 1 stretch, with the sound around the speech that belongs to it\.")
        two_lines = pick(turns()[0], **ONLY_LOW)["report"].splitlines()[1]
        self.assertRegex(two_lines, r"^Picked: \d\.\d s in 2 stretches, with the sound around the speech that belongs to it\.")

    def test_the_report_lists_two_hundred_stretches_and_counts_the_rest(self):
        hz = []
        for k in range(230):                                                    # 230 runs of 0.3 s, the two voices by turns
            hz += [0.0] * 20 + [120.0 if k % 2 else 330.0] * 30
        hz += [0.0] * 20
        r = given(hz, [-20.0 if v else -80.0 for v in hz], **ONLY_LOW)
        listed = r["report"].split("Stretches (start-end, middle pitch):\n")[1].splitlines()
        self.assertEqual(len(listed), 201)
        self.assertRegex(listed[199], r"^\d\d:\d\d\.\d-\d\d:\d\d\.\d\s+\d+ Hz\s+(picked|left)$")
        self.assertEqual(listed[200], "... and 30 more")
        self.assertEqual(len(r["pick"]["stretches"]), 230)                     # the pick hands on all of them

    def test_sound_without_pitch_is_taken_when_most_of_it_lies_under_the_mask(self):
        # the picked stretch grows 0.3 s into the noise after it and gets 0.1 s of room: 0.4 s of it
        for noise, kind in ((100, "no pitch, left"), (60, "no pitch, taken with its neighbours")):
            hz = [0.0] * 50 + [120.0] * 100 + [0.0] * (noise + 50)
            db = [-80.0] * 50 + [-20.0] * 100 + [-35.0] * noise + [-80.0] * 50
            r = given(hz, db, **ONLY_LOW)
            self.assertEqual([s[3] for s in r["pick"]["stretches"]], ["picked", kind], noise)

    def test_a_line_of_several_runs_shows_the_middle_pitch_of_all_of_them(self):
        hz = [0.0] * 50 + [120.0] * 20 + [0.0] * 20 + [150.0] * 100 + [0.0] * 50  # two runs of one kind, 0.2 s apart: one line
        r = given(hz, [-20.0 if v else -80.0 for v in hz])
        self.assertEqual([s[2] for s in r["pick"]["stretches"]], [150.0])       # 20 steps at 120 Hz and 100 at 150 Hz
        self.assertRegex(r["report"].splitlines()[-1], r"^00:00\.5-00:01\.9\s+150 Hz\s+picked$")

    def test_the_marks_of_the_chart_are_rounded_to_the_nearest(self):
        hz = [0.0] * 50 + [220.0] * 38 + [0.0] * 50                               # 0.38 s: 1.9 marks of 0.2 s
        report = given(hz, [-20.0 if v else -80.0 for v in hz])["report"]
        self.assertEqual([line.count("#") for line in report.splitlines() if "#" in line], [2])


# ================================================================ the rules of the picking, after the first review
# (two groups of pitch; how far a border reaches; where the mask joins; chains of short runs)



def moving(low, high, runs):
    """One voice that moves between two pitches: `runs` stretches of 1 s with 0.4 s of silence between them."""
    parts = [quiet(0.4)]
    for k in range(runs):
        parts += [voice(low if k % 2 == 0 else high, 1.0, seed=k), quiet(0.4)]
    return parts


def stepped(*parts, pause=20):
    """Runs given as (Hz, steps), a pause between them -> what find_runs makes of them, and the pitch per step."""
    hz = []
    for f0, n in parts:
        hz += [0.0] * pause + [float(f0)] * n
    hz = np.array(hz + [0.0] * pause, dtype=np.float32)
    return V.find_runs(hz, 60.0, 1000.0), hz


def given(hz, db, sr=SR, **settings):
    """pick_voice on a sound whose pitch and level per step are given, not read from it."""
    hz, db = np.asarray(hz, dtype=np.float32), np.asarray(db, dtype=np.float64)
    x = torch.zeros(1, len(hz) * sr // 100)
    with mock.patch.object(V, "yin", lambda at16, steps: hz.copy()), mock.patch.object(V, "step_levels", lambda at16, steps: db.copy()):
        return V.pick_voice(x, sr, **{**ALL, **settings})


def edges(result, sr=SR):
    """(first, one past the last) sample of every block of the mask that is above 0."""
    return V.blocks((result["pick"]["mask"] > 0).numpy())


def parts_exactly(test, runs, hz):
    """The value lies between the two groups it is given with: the runs under it are the lower group, to the step."""
    groups, value = V.pitch_groups(runs, hz)
    test.assertEqual(len(groups), 2)
    under = sum(r["steps"] for r in runs if r["hz"] < value)
    over = sum(r["steps"] for r in runs if r["hz"] > value)
    test.assertEqual((under, over), (round(groups[0][3] * 100), round(groups[1][3] * 100)), value)
    return groups, value


class GroupRuleTest(unittest.TestCase):
    def test_a_second_voice_that_says_a_few_words_is_a_group_however_long_the_first_speaks(self):
        report = pick(join(*moving(80, 120, 40), voice(330, 1.5), quiet(0.4)))["report"]          # 40 s and 1.5 s
        self.assertIn("Two groups of pitch", report)
        self.assertRegex(report, r"and around 3[23]\d Hz \(\d+ to \d+, 1\.[45] s\)\.")
        self.assertIn("To pick only the lower one set pitch_high_hz to 200; only the higher one: pitch_low_hz 200.", report)
        report = pick(join(*moving(220, 330, 40), voice(80, 1.5), quiet(0.4)))["report"]           # and a short low voice under a long high one
        self.assertRegex(report, r"Two groups of pitch: around (79|80|81) Hz \(\d+ to \d+, 1\.[45] s\) and around ")
        self.assertIn("To pick only the lower one set pitch_high_hz to 135; only the higher one: pitch_low_hz 135.", report)

    def test_a_stray_piece_far_away_is_no_group_and_neither_is_less_than_a_second(self):
        for seconds in (0.15, 0.9):
            report = pick(join(*moving(80, 120, 40), quiet(0.6), voice(330, seconds), quiet(0.4)))["report"]      # a second after the last word
            self.assertRegex(report, r"\d\d:\d\d\.\d-\d\d:\d\d\.\d\s+3[23]\d Hz\s+picked", seconds)   # it was heard
            self.assertIn("One group of pitch", report, seconds)
            self.assertNotIn("Two groups of pitch", report, seconds)

    def test_each_side_needs_one_second_to_the_step(self):
        groups, value = V.pitch_groups(*stepped((80, 1500), (120, 1500), (330, 99)))
        self.assertEqual((len(groups), value), (1, 0.0))
        groups, value = V.pitch_groups(*stepped((80, 1500), (120, 1500), (330, 100)))
        self.assertEqual((len(groups), value), (2, 200.0))
        self.assertEqual([round(g[3], 2) for g in groups], [30.0, 1.0])
        groups, value = V.pitch_groups(*stepped((80, 100), (220, 1500), (330, 1500)))               # the short one below
        self.assertEqual((len(groups), value), (2, 135.0))
        self.assertEqual(len(V.pitch_groups(*stepped((80, 99), (220, 1500), (330, 1500)))[0]), 1)

    def test_the_middles_of_the_two_sides_must_be_eight_semitones_apart(self):
        self.assertEqual(len(V.pitch_groups(*stepped((80, 500), (120, 500)))[0]), 1)                # 7.0 semitones
        self.assertEqual(len(V.pitch_groups(*stepped((220, 500), (330, 500)))[0]), 1)               # 7.0
        groups, value = V.pitch_groups(*stepped((120, 500), (220, 500)))                            # 10.5
        self.assertEqual((len(groups), value), (2, 160.0))
        self.assertEqual([g[0] for g in groups], [120.0, 220.0])

    def test_ten_semitones_crossed_in_small_steps_are_one_voice_and_jumped_they_are_two(self):
        ladder = [(float(f0), 100) for f0 in np.geomspace(120, 220, 22)]                             # half a semitone from run to run
        groups, value = V.pitch_groups(*stepped(*ladder))
        self.assertEqual((len(groups), value), (1, 0.0))
        self.assertEqual(round(groups[0][3], 2), 22.0)
        self.assertEqual(len(V.pitch_groups(*stepped((120, 1100), (220, 1100)))[0]), 2)

    def test_the_middle_of_a_side_weighs_every_run_by_its_length(self):
        runs, hz = stepped((220, 3000), *[(330, 20)] * 5, (500, 150))                                 # above 220: five short runs at 330 and 1.5 s at 500
        groups, value = parts_exactly(self, runs, hz)                                                # by length the middle of those is 500, by count 330
        self.assertEqual(value, 270.0)
        self.assertEqual([round(g[3], 2) for g in groups], [30.0, 2.5])

    def test_a_stray_run_in_the_emptiest_stretch_does_not_close_it(self):
        runs, hz = stepped((80, 1000), (120, 10), (220, 300), (500, 500))
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 160.0)                                                               # between 120 and 220; without the rule: 330
        self.assertEqual([round(g[3], 2) for g in groups], [10.1, 8.0])

    def test_the_value_lies_in_the_widest_gap_of_that_stretch(self):
        runs, hz = stepped((80, 3000), (120, 10), (220, 10), (330, 300))
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 160.0)                                                               # not 100 (between 80 and the stray at 120)
        self.assertEqual([round(g[3], 2) for g in groups], [30.1, 3.1])

    def test_of_two_far_groups_the_one_with_more_speech_is_parted_off(self):
        runs, hz = stepped((80, 150), (220, 3000), (500, 600))                                        # 1.5 s far below, 6 s far above
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 330.0)
        self.assertEqual([g[0] for g in groups], [220.0, 500.0])
        runs, hz = stepped((80, 600), (220, 3000), (500, 150))                                        # and the other way round
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 135.0)

    def test_a_place_with_little_room_loses_to_one_with_much(self):
        runs, hz = stepped((80, 3000), (120, 150), (330, 200))                                        # 80 | 120 parts off more speech, 120 | 330 over far more room
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 200.0)
        self.assertEqual([round(g[3], 2) for g in groups], [31.5, 2.0])

    def test_the_value_always_lies_between_the_two_groups_it_is_given_with(self):
        ladder = [(float(f0), 100) for f0 in np.geomspace(120, 330, 60)]                             # 17.5 semitones without a gap: neighbours 2 to 6 Hz apart
        runs, hz = stepped(*ladder)
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 202.0)                                                               # between runs at 200.7 and 204.2 Hz: 200 would lie under both
        x, _ = turns()
        report = pick(x)["report"]
        self.assertIn("set pitch_high_hz to 200;", report)                                           # where there is room the value is a round one


class BorderReachTest(unittest.TestCase):
    def layout(self, gap, quiet_steps):
        hz = [0.0] * 50 + [120.0] * 100 + [0.0] * gap + [330.0] * 100 + [0.0] * 50
        db = np.array([-80.0] * 50 + [-20.0] * 100 + [-40.0] * gap + [-20.0] * 100 + [-80.0] * 50)       # noise without a pause between the two
        for step, level in quiet_steps.items():
            db[step] = level
        return hz, db

    def test_the_border_to_a_voice_that_is_left_is_looked_for_only_where_both_could_get_to(self):
        # the picked run ends at step 150 and can get to 190 (0.30 s of sound and 0.10 s of room); the other
        # run, were it picked, would get back 35 steps (0.30 and 0.05) from its start
        # (steps between the two runs, the quiet steps in the noise, where the stretch ends, and where it starts when the sound is turned round)
        for gap, quiet_steps, end, start in ((30, {160: -50.0, 175: -45.0}, 160, 170),      # all of the gap is within reach of both: its quietest step
                                             (60, {160: -50.0, 180: -45.0}, 180, 180),      # both get to 175-190: the quietest step in there, not step 160
                                             (74, {160: -50.0, 188: -45.0}, 189, 190),      # both get to step 189 only
                                             (75, {160: -50.0, 188: -45.0}, 190, 190),      # out of each other's reach: no border, the whole reach
                                             (300, {160: -50.0, 188: -45.0}, 190, 415)):
            hz, db = self.layout(gap, quiet_steps)
            r = given(hz, db, **ONLY_LOW)
            self.assertEqual(edges(r), [(at(0.445), at((end - 0.5) / 100))], gap)
            self.assertEqual([s[3] for s in r["pick"]["stretches"] if s[2] > 0], ["picked", "left"], gap)
            r = given(hz[::-1], db[::-1].copy(), **ONLY_LOW)                                        # the same from the other side
            self.assertEqual(edges(r), [(at((start - 0.5) / 100), at((150 + gap + 100 + 10 - 0.5) / 100))], gap)

    def test_where_a_picked_stretch_ends_does_not_hang_on_a_voice_that_speaks_seconds_later(self):
        tail = [quiet(0.5), voice(LOW, 1.0), quiet(0.03), hiss(0.08, level=0.05), quiet(3.0)]        # a closure and a burst end the word
        alone = pick(join(*tail, quiet(1.5)), **ONLY_LOW)
        with_other = pick(join(*tail, voice(HIGH, 1.0), quiet(0.5)), **ONLY_LOW)
        self.assertEqual(len(edges(alone)), 1)
        self.assertEqual(edges(alone), edges(with_other))
        self.assertAlmostEqual(edges(with_other)[0][1] / SR, 1.605, delta=0.0015)                    # 0.10 s after the voice: the burst is in it
        head = [hiss(0.08, level=0.05), quiet(0.03), voice(LOW, 1.0), quiet(0.5)]
        alone = pick(join(quiet(1.5), quiet(3.0), *head), **ONLY_LOW)
        with_other = pick(join(quiet(0.5), voice(HIGH, 1.0), quiet(3.0), *head), **ONLY_LOW)
        self.assertEqual(edges(alone), edges(with_other))
        self.assertAlmostEqual(edges(with_other)[0][0] / SR, 4.555, delta=0.0015)                    # 0.05 s before the voice

    def test_a_pause_between_a_picked_voice_and_one_that_is_left_is_parted_in_its_middle(self):
        hz = [0.0] * 50 + [120.0] * 100 + [0.0] * 20 + [330.0] * 100 + [0.0] * 50
        db = np.array([-80.0] * 50 + [-20.0] * 100 + [-80.0] * 20 + [-20.0] * 100 + [-80.0] * 50)
        self.assertEqual(edges(given(hz, db, **ONLY_LOW)), [(at(0.445), at(1.595))])                  # the pause is steps 150 to 170: the border at 160
        self.assertEqual(edges(given(hz[::-1], db[::-1].copy(), **ONLY_LOW)), [(at(1.645), at(2.795))])

    def test_the_border_is_looked_for_only_as_far_as_the_picked_stretch_itself_reaches(self):
        # 0.30 s of noise after the picked run, then 0.30 s of pause up to the other voice: the stretch reaches step 190,
        # so the pause it can get to is steps 180 to 190 and the border lies at 185, not in the middle of the whole pause
        hz = [0.0] * 50 + [120.0] * 100 + [0.0] * 60 + [330.0] * 100 + [0.0] * 50
        db = np.array([-80.0] * 50 + [-20.0] * 100 + [-40.0] * 30 + [-80.0] * 30 + [-20.0] * 100 + [-80.0] * 50)
        self.assertEqual(edges(given(hz, db, **ONLY_LOW)), [(at(0.445), at(1.845))])
        self.assertEqual(edges(given(hz[::-1], db[::-1].copy(), **ONLY_LOW)), [(at(1.765), at(3.195))])


class MaskJoinTest(unittest.TestCase):
    def test_a_run_that_is_left_is_never_under_the_mask_however_short_it_is(self):
        # noise, its quietest step last, then 0.08 s of the other voice and the picked voice at once: 0.09 s between the two picked stretches
        hz = [120.0] * 50 + [0.0] * 20 + [330.0] * 8 + [120.0] * 50
        db = [-20.0] * 50 + [-40.0] * 19 + [-45.0] + [-20.0] * 8 + [-20.0] * 50
        for sr in (16000, 44100, 48000):
            for flip, (a, b) in ((False, (70, 78)), (True, (50, 58))):
                r = given(hz[::-1] if flip else hz, db[::-1] if flip else db, sr, **ONLY_LOW)
                mask = r["pick"]["mask"]
                self.assertEqual([s[3] for s in r["pick"]["stretches"] if s[2] > 0], ["picked", "left", "picked"], (sr, flip))
                self.assertEqual(float(mask[at((a - 0.5) / 100, sr):at((b - 0.5) / 100, sr)].max()), 0.0, (sr, flip))
                self.assertEqual(len(edges(r, sr)), 2, (sr, flip))

    def test_stretches_are_joined_only_when_they_are_closer_than_the_shortest_run(self):
        self.assertLess(V.MASK_JOIN_S, V.RUN_MIN_S)
        for sr in (16000, 44100):
            mask = V.make_mask([(1.0, 2.0), (2.08, 3.0)], at(4.0, sr), sr)                           # 0.08 s apart: room for a run that is left
            self.assertTrue(bool((mask[at(2.0, sr):at(2.08, sr)] == 0).all()), sr)
            mask = V.make_mask([(1.0, 2.0), (2.05, 3.0)], at(4.0, sr), sr)
            self.assertTrue(bool((mask[at(1.03, sr):at(2.97, sr)] == 1).all()), sr)

    def test_stretches_just_closer_than_seven_hundredths_of_a_second_are_one_and_just_farther_are_two(self):
        for sr in (16000, 44100, 48000):
            for gap, joined in ((at(0.07, sr) - 1, True), (at(0.07, sr), False), (at(0.07, sr) + 1, False)):   # in samples, a sample either side, and exactly that far: not closer, two
                mask = V.make_mask([(1.0, 2.0), ((2 * sr + gap) / sr, 3.0)], 4 * sr, sr)
                self.assertEqual(float(mask[2 * sr:2 * sr + gap].min()) == 1.0, joined, (sr, gap))
                self.assertEqual(float(mask[2 * sr:2 * sr + gap].max()) == 0.0, not joined, (sr, gap))
        mask = V.make_mask([(1.0, 2.0), (2.07, 3.0)], at(4.0), SR)                                     # exactly that far apart: not closer, two
        self.assertEqual(float(mask[at(2.0):at(2.07)].max()), 0.0)

    def test_picked_runs_closer_than_six_tenths_of_a_second_are_one_stretch(self):
        for gap, count in ((59, 1), (60, 2)):                                                           # steps of silence between two picked runs
            hz = [0.0] * 50 + [120.0] * 100 + [0.0] * gap + [120.0] * 100 + [0.0] * 50
            r = given(hz, [-20.0 if v else -80.0 for v in hz], **ONLY_LOW)
            self.assertEqual(len(edges(r)), count, gap)
            self.assertEqual([s[3] for s in r["pick"]["stretches"]], ["picked"] * count, gap)

    def test_made_up_layouts_keep_what_is_promised(self):
        rng = np.random.default_rng(11)
        seen = 0
        for trial in range(1200):
            steps = int(rng.integers(40, 400))
            hz, db, k = np.zeros(steps, dtype=np.float32), np.full(steps, -80.0), 0
            while k < steps:
                kind = rng.choice(["low", "high", "noise", "pause"], p=[0.3, 0.3, 0.2, 0.2])
                e = min(steps, k + int(rng.choice([1, 2, 3, 5, 8, 9, 10, 12, 15, 16, 20, 29, 30, 31, 40, 60, 61])))
                if kind in ("low", "high"):
                    hz[k:e] = 120.0 if kind == "low" else 330.0
                    db[k:e] = -20 + rng.normal(0, 2, e - k)
                elif kind == "noise":
                    db[k:e] = -35 + rng.normal(0, 3, e - k)
                k = e
            sounding = V.sounding_steps(db, 35.0)
            runs = V.find_runs(np.where(sounding, hz, 0.0), 60.0, 200.0)
            r = given(hz, db, **ONLY_LOW)
            mask = r["pick"]["mask"]
            for run in runs:
                if run["kind"] == "left":
                    seen += 1
                    a, b = at(max(0.0, (run["start"] - 0.5) / 100)), at((run["end"] - 0.5) / 100)
                    self.assertEqual(float(mask[a:b].max()), 0.0, (trial, run["start"], run["end"]))
            near = int(round(V.RUN_GAP_S / V.STEP_S))
            for i in range(1, len(runs) - 1):                                                        # no short run is left standing between two of the other kind
                run, p, q = runs[i], runs[i - 1], runs[i + 1]
                island = ((run["end"] - run["start"]) * V.STEP_S < V.SLIP_S - 1e-9 and p["kind"] == q["kind"] != run["kind"]
                          and run["start"] - p["end"] <= near and q["start"] - run["end"] <= near)
                self.assertFalse(island, (trial, i))
        self.assertGreater(seen, 1000)


class ChainTest(unittest.TestCase):
    def kinds(self, hz):
        return "".join(r["kind"][0] for r in V.find_runs(np.array(hz, dtype=np.float32), 60.0, 200.0))

    def test_a_chain_of_short_runs_is_settled_from_its_ends_inwards(self):
        A, B, a, b = [120.0] * 50, [330.0] * 50, [120.0] * 12, [330.0] * 12
        self.assertEqual(self.kinds(A + b + a + B), "ppll")                    # the change of voice lies in the middle of the chain
        self.assertEqual(self.kinds(A + b + a + b + A), "ppppp")               # two slips in one voice: no hole
        self.assertEqual(self.kinds(B + a + b + a + B), "lllll")
        self.assertEqual(self.kinds(A + b + a + b + a + B), "ppplll")
        self.assertEqual(self.kinds(A + b + a + b + a + b + A), "ppppppp")
        self.assertEqual(self.kinds(b + a + b + A), "llpp")                    # with nothing before it the first run stands as it is
        self.assertEqual(self.kinds(A + b + a + [0.0] * 20 + B), "pppl")       # a pause ends the chain
        self.assertEqual(self.kinds(A + [330.0] * 35 + a + b + A), "pllpp")    # 0.35 s is no slip: it stands, and the chain is settled against it

    def test_two_slips_close_together_make_no_hole(self):
        x = join(quiet(0.5), voice(LOW, 1.0), voice(HIGH, 0.1), voice(LOW, 0.12), voice(HIGH, 0.1), voice(LOW, 1.0), quiet(0.5))
        r = pick(x, **ONLY_LOW)
        self.assertTrue(bool((mask_between(r, 0.56, 2.76) == 1).all()))

    def test_a_chain_of_any_length_is_settled_round_after_round(self):
        A, a, b = [120.0] * 50, [120.0] * 12, [330.0] * 12
        self.assertEqual(self.kinds(A + (b + a) * 4 + b + A), "p" * 11)                 # nine short runs between two long ones
        self.assertEqual(self.kinds(A + (b + a) * 6 + b + A), "p" * 15)

    def test_a_slip_is_told_by_its_length_not_by_its_steps_with_a_pitch(self):
        A = [120.0] * 50
        self.assertEqual(self.kinds(A + [330.0] * 12 + [0.0] * 10 + [330.0] * 12 + A), "plp")      # 0.34 s long, 0.24 s of it with a pitch
        self.assertEqual(self.kinds(A + [330.0] * 24 + A), "ppp")

    def test_a_run_shorter_than_three_tenths_of_a_second_is_a_slip_and_one_that_long_is_not(self):
        A = [120.0] * 50
        self.assertEqual(self.kinds(A + [330.0] * 29 + A), "ppp")
        self.assertEqual(self.kinds(A + [330.0] * 30 + A), "plp")
        self.assertEqual(self.kinds([330.0] * 50 + [120.0] * 29 + [330.0] * 50), "lll")
        self.assertEqual(self.kinds([330.0] * 50 + [120.0] * 30 + [330.0] * 50), "lpl")


# ================================================================ what the second review found untested

class ConvertGapsTest(WithApplio):
    node = ConvertNodeTest.node

    def test_the_line_about_the_index_is_found_wherever_it_stands_in_what_applio_prints(self):
        for mode in ("no_index_then_a_bar", "no_index_inside_a_line"):                     # a progress bar written over it; a time before it
            self.applio.mode(mode)
            text = message(self, self.convert, voice(220, 0.5))
            self.assertIn("Applio could not read the index file and would have converted without it.", text, mode)
            self.assertEqual(self.applio.left_in_temp(), [], mode)

    def test_letters_the_console_cannot_show_do_not_stop_the_conversion(self):
        self.applio.mode("odd_letters")                                                    # bytes that are no UTF-8
        out, rate, lines, _ = self.convert(voice(220, 0.5))
        self.assertEqual((rate, len(out)), (48000, 24000))
        self.assertIn("[BFSNodes] Voice Convert | caf", self.out.getvalue())
        self.assertTrue(any(line.endswith(" done") for line in lines), lines)

        def refuse(*args, **kwargs):                                                       # a console in an old code page
            raise UnicodeEncodeError("charmap", "x", 0, 1, "character maps to <undefined>")

        self.applio.mode("talk")                                                           # 2 MB: more than a pipe holds
        with mock.patch.object(V, "print", refuse, create=True):
            out, rate, lines, took = self.convert(voice(220, 0.5), max_seconds=8.0)
        self.assertEqual(len(out), 24000)
        self.assertEqual(lines[-2], "the last line")
        self.assertLess(took, 8.0)

    def test_a_python_that_cannot_be_started_is_said_in_plain_words(self):
        missing = os.path.join(self.applio.folder, ".venv", "bin", "no_such_python")
        with mock.patch.object(V, "find_python", lambda folder: missing):
            text = message(self, self.convert, voice(220, 0.5))
        self.assertTrue(text.startswith("BFS Voice Convert: Applio's Python could not be started ("), text)
        self.assertIn("no_such_python", text)
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_applios_own_python_runs_core_py_in_applios_folder(self):
        calls = []

        def run(argv, cwd, env, max_seconds, label, watch=()):
            calls.append((list(argv), cwd))
            raise V.TookTooLong([])

        own = os.path.join(self.applio.folder, ".venv", "bin", "python")                   # not the Python these tests run under
        with mock.patch.object(V, "find_python", lambda folder: own), mock.patch.object(V, "run_program", run):
            folder = self.found()["folder"]
            message(self, self.convert, voice(220, 0.5))
        (argv, cwd), = calls
        self.assertEqual(argv[:3], [own, "core.py", "infer"])
        self.assertEqual(cwd, folder)

    def test_a_result_that_holds_no_numbers_is_no_sound(self):
        self.applio.mode("not_numbers")
        text = message(self, self.convert, voice(220, 0.5))
        self.assertIn("BFS Voice Convert: Applio wrote no sound (it ended with code 0", text)

    def test_the_report_names_the_voice_file_and_the_index_that_were_used(self):
        x = join(quiet(0.3), voice(220, 1.0), quiet(0.3))
        report = self.node(x)[1]
        self.assertIn("BFS Voice Convert: voice 'anna', file anna_150e_19800s.pth, index anna.index (index_rate 0.5).", report)
        self.assertTrue(self.applio.option("--index-path").endswith(os.path.join("anna", "anna.index")))
        report = self.node(x, index_rate=0.0)[1]
        self.assertIn("file anna_150e_19800s.pth, no index (index_rate 0).", report)
        self.assertEqual(self.applio.option("--index-path"), "")
        report = self.node(x, voice_file="anna_25e_3300s.pth", index_rate=0.75)[1]
        self.assertIn("voice 'anna', file anna_25e_3300s.pth, index anna.index (index_rate 0.75).", report)
        self.assertTrue(self.applio.option("--pth-path").endswith(os.path.join("anna", "anna_25e_3300s.pth")))

    def test_a_missing_index_is_said_before_the_run_is_queued(self):
        check = V.BFSVoiceConvert.VALIDATE_INPUTS
        self.assertIs(check("", "", 0.5), True)
        bare = Applio(self, index=False)
        with mock.patch.dict(os.environ, {"BFS_APPLIO_FOLDER": bare.folder}):
            self.assertIn("the voice 'anna' has no index file (anna.index)", check("", "", 0.5))
            self.assertIs(check("", "", 0.0), True)                                        # without the index nothing is missing

    def test_quiet_speech_is_converted_and_only_silence_is_not(self):
        report = self.node(join(quiet(0.3), voice(220, 1.0, level=0.004), quiet(0.3)))[1]  # 34 dB below the other tests' voice
        self.assertIsNotNone(self.applio.seen())
        self.assertIn("Converted 1.6 s of sound", report)

    def test_room_on_the_graphics_card_is_made_before_applio_starts_and_not_for_silence(self):
        order = []

        def convert(*args, **kwargs):
            order.append("applio")
            return torch.zeros(48000), 48000, [], 1.0

        with mock.patch.object(V, "_free_memory", lambda: order.append("room")), mock.patch.object(V, "convert_voice", convert):
            self.node(join(quiet(0.3), voice(220, 1.0), quiet(0.3)))
            self.assertEqual(order, ["room", "applio"])
            self.node(quiet(1.0))
            self.assertEqual(order, ["room", "applio"])

    def test_a_cancelled_run_is_asked_of_comfyui_and_without_comfyui_nothing_is_asked(self):
        class Interrupted(BaseException):
            pass

        def stop():
            raise Interrupted()

        package, management = mock.MagicMock(), mock.MagicMock()
        management.throw_exception_if_processing_interrupted = stop
        package.model_management = management
        with mock.patch.dict(sys.modules, {"comfy": package, "comfy.model_management": management}):
            self.assertRaises(Interrupted, REAL_CHECK)
        with mock.patch.dict(sys.modules, {"comfy": None, "comfy.model_management": None}):
            self.assertIsNone(REAL_CHECK())

    def test_the_pitch_for_the_shift_is_read_from_the_average_of_the_channels(self):
        x = join(quiet(0.5), voice(220, 1.5), quiet(0.5))                                  # the voice's training clips are at 330 Hz
        self.node(x)
        self.assertEqual(self.applio.option("--pitch"), "7")
        self.node(torch.stack([torch.zeros_like(x), x]))                                   # the first channel silent, the voice in the second
        self.assertEqual(self.applio.option("--pitch"), "7")

    def test_what_applio_printed_is_all_read_before_the_result_is_judged(self):
        released = threading.Event()
        self.addCleanup(released.set)

        class Waited(threading.Thread):                                                    # the reader goes on only once it is waited for
            def join(self, timeout=None):
                released.set()
                return super().join(timeout)

        self.applio.mode("no_index")                                                       # the index line comes right after the first line
        with mock.patch.object(V, "threading", mock.Mock(Thread=Waited)), \
                mock.patch.object(V, "print", lambda *args, **kwargs: released.wait(10.0), create=True):
            text = message(self, self.convert, voice(220, 0.5))
        self.assertIn("Applio could not read the index file and would have converted without it.", text)
        self.assertEqual(self.applio.left_in_temp(), [])

    def report_of(self, x, sr=SR):
        """The node's report on x, and the sound it handed to the conversion; the conversion is stood in for, no program is run."""
        handed_over = []

        def convert(mono, rate, found, **kwargs):
            handed_over.append(mono.clone())
            return torch.zeros(int(round(mono.numel() * 48000 / rate))), 48000, [], 1.0

        with mock.patch.object(V, "convert_voice", convert):
            _, report = self.node(x, sr, pitch_shift="semitones")
        (converted,) = handed_over
        return report, converted

    def test_cuts_past_the_twentieth_are_counted_not_listed(self):
        LongRunTest.small(self)
        report, converted = self.report_of(tone_with_clicks(70.0))
        pieces = V.plan_pieces(converted, SR)
        cuts = [V.stamp(b / SR) for (_, b), (a, _) in zip(pieces[:-1], pieces[1:]) if a == b]
        self.assertGreater(len(cuts), 21)
        self.assertIn(f"Cut where there was no silence of more than 0.2 s: at {', '.join(cuts[:20])} and {len(cuts) - 20} more.", report)

    def test_silence_left_out_is_named_from_five_hundredths_of_a_second(self):
        LongRunTest.small(self)
        for pause, left_out in ((0.24, 0.04), (0.26, 0.06)):                               # a piece keeps 0.1 s of the silence at each end
            x = tone_with_clicks(5.0)
            x[at(2.3):at(2.3 + pause)] = 0.0
            report, _ = self.report_of(x)
            pieces = V.plan_pieces(x, SR)
            self.assertEqual(len(pieces), 2, pause)
            self.assertAlmostEqual((len(x) - sum(b - a for a, b in pieces)) / SR, left_out, delta=1e-9)
            if left_out < 0.05:
                self.assertNotIn("of silence were not given to Applio", report)
            else:
                self.assertIn("\n0.1 s of silence were not given to Applio and are silent in the result.", report)

    def test_the_report_counts_the_pieces_of_the_sound_that_was_converted(self):
        LongRunTest.small(self)
        first = quiet(10.0)
        first[at(1.0):at(2.0)] = hiss(1.0)                                                 # the first channel alone: one piece
        second = tone_with_clicks(10.0)
        report, converted = self.report_of(torch.stack([first, second]))
        self.assertTrue(torch.equal(converted, torch.stack([first, second]).mean(0)))
        pieces = V.plan_pieces(converted, SR)
        self.assertGreater(len(pieces), 3)
        self.assertEqual(len(V.plan_pieces(first, SR)), 1)
        self.assertIn(f"Converted 10.0 s of sound in {len(pieces)} pieces, each in a run of Applio of its own; it took 1.0 s.", report)


# ================================================================ a long sound is converted in pieces

def levels_noise(seconds, sr, seed):
    """Noise without any silence, in louder and quieter half seconds."""
    g = torch.Generator().manual_seed(seed)
    n = int(round(seconds * sr))
    level = 0.2 + 0.8 * (torch.rand(int(seconds * 2) + 1, generator=g) > 0.3).float()
    return 0.05 * torch.randn(n, generator=g) * level.repeat_interleave(int(math.ceil(sr / 2)))[:n]


def bursts(seconds, sr, seed):
    """Bursts of noise of 0.5 to 40 s with exact silence of 0.05 to 5 s between them."""
    rng = np.random.default_rng(seed)
    x = torch.zeros(int(round(seconds * sr)))
    pos = float(rng.uniform(0.0, 2.0))
    while pos < seconds:
        length = float(rng.uniform(0.5, 40.0))
        a, b = int(pos * sr), min(x.numel(), int((pos + length) * sr))
        x[a:b] = 0.05 * torch.randn(b - a, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30))))
        pos += length + float(rng.uniform(0.05, 5.0))
    return x


def weights_added(pieces, samples, sr, to):
    total = torch.zeros(int(round(samples * to / sr)))
    each = []
    for k in range(len(pieces)):
        at, w = V.piece_weight(k, pieces, samples, sr, to)
        total[at:at + w.numel()] += w
        each.append((at, w))
    return total, each


class PiecesTest(unittest.TestCase):
    """Where a long sound is cut for Applio, and how the pieces are put back. No program is run."""

    def test_a_sound_of_up_to_thirty_seconds_is_one_piece_the_whole_of_it(self):
        for sr in (16000, 44100):
            x = join(quiet(1.0, sr), voice(220, 28.0, sr=sr), quiet(1.0, sr))
            self.assertEqual(len(x), 30 * sr)
            self.assertEqual(V.plan_pieces(x, sr), [(0, len(x))], sr)
            self.assertEqual(V.plan_pieces(quiet(30.0, sr), sr), [(0, 30 * sr)], sr)       # even silence: as it always was

    def test_no_piece_with_what_is_handed_along_is_longer_than_thirty_seconds(self):
        sounds = [(seconds, sr, kind) for kind in (levels_noise, bursts)
                  for seconds, sr in ((31, 16000), (33.3, 44100), (47, 16000), (61, 44100), (95, 16000), (130, 44100), (180, 16000),
                                      (300, 44100), (610, 16000), (1800, 16000))]
        self.assertEqual(len(sounds), 20)
        count = 0
        for k, (seconds, sr, kind) in enumerate(sounds):
            x = kind(seconds, sr, seed=k)
            pieces = V.plan_pieces(x, sr)
            step = int(round(sr * V.STEP_S))
            why = (seconds, sr, kind.__name__)
            count += len(pieces)
            for a, b in pieces:
                self.assertLess(a, b, why)
                first, end = V.handed((a, b), len(x), sr)
                self.assertTrue(0 <= first <= a and b <= end <= len(x), why)
                self.assertLessEqual(end - first, 30 * sr + step, why)
            for (_, b), (a, _) in zip(pieces[:-1], pieces[1:]):
                self.assertLessEqual(b, a, why)                                          # in order, never overlapping
            inside = torch.zeros(len(x), dtype=torch.bool)
            for a, b in pieces:
                inside[a:b] = True
            self.assertEqual(int((x.abs() > V.NOTHING)[~inside].sum()), 0, why)         # no sound is left out
            del x, inside
        self.assertGreater(count, 100)                                                   # it was cut, and often

    def test_a_piece_begins_and_ends_a_tenth_of_a_second_into_the_silence_around_its_sound(self):
        for sr in (16000, 44100):
            x = quiet(300.0, sr)
            for a, b in ((5.0, 10.0), (200.0, 205.0)):
                x[at(a, sr):at(b, sr)] = hiss(b - a, sr)
            self.assertEqual(V.plan_pieces(x, sr), [(at(4.9, sr), at(10.1, sr)), (at(199.9, sr), at(205.1, sr))], sr)

    def test_where_a_piece_must_end_the_cut_is_the_middle_of_the_longest_silence_in_its_last_eight_seconds(self):
        x = tone_with_clicks(40.0)
        x[at(22.0):at(22.3)] = 0.0
        x[at(25.0):at(25.9)] = 0.0
        self.assertEqual(V.plan_pieces(x, SR), [(0, at(25.1)), (at(25.8), at(40.0))])
        x = tone_with_clicks(40.0)
        x[at(25.0):at(25.1)] = 0.0
        self.assertEqual(V.plan_pieces(x, SR), [(0, at(25.05)), (at(25.05), at(40.0))])

    def test_without_silence_the_cut_is_the_middle_of_the_quietest_hundredth_of_a_second(self):
        x = hiss(40.0, level=0.1)
        x[at(24.37):at(24.38)] *= 0.01
        self.assertEqual(V.plan_pieces(x, SR), [(0, at(24.375)), (at(24.375), at(40.0))])

    def test_a_cut_never_leaves_less_than_two_seconds_for_the_last_piece(self):
        x = join(hiss(29.0, level=0.1), quiet(2.0))
        x[at(27.5):at(27.51)] *= 0.01                                                   # the quietest moment, 1.6 s before the end of the sound
        pieces = V.plan_pieces(x, SR)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0][1], pieces[1][0])
        self.assertGreaterEqual((pieces[1][1] - pieces[1][0]) / SR, 2.0)

    def test_the_weights_of_two_pieces_that_touch_add_up_to_one_and_cross_over_twenty_milliseconds(self):
        for sr in (16000, 44100):
            n, a = 40 * sr, at(25.0537, sr)
            pieces = [(0, a), (a, n)]
            total, ((at0, w0), (at1, w1)) = weights_added(pieces, n, sr, 48000)
            self.assertLess(float((total - 1.0).abs().max()), 1e-6, sr)
            cut = int(round(a * 48000 / sr))
            self.assertEqual(float(w0[cut - at0 + 480:].abs().max()), 0.0, sr)          # 0 from 10 ms past the cut
            self.assertEqual(float(w1[:cut - at1 - 480].abs().max()), 0.0, sr)          # and 10 ms before it
            self.assertAlmostEqual(float(w0[cut - at0]), 0.5, delta=0.002)
            self.assertAlmostEqual(float(w1[cut - at1]), 0.5, delta=0.002)
            self.assertEqual(float(w0[:cut - at0 - 480].min()), 1.0, sr)
            self.assertEqual(float(w1[cut - at1 + 480:].min()), 1.0, sr)

    def test_an_end_in_silence_fades_inside_the_piece_and_the_ends_of_the_sound_do_not_fade(self):
        sr, n = SR, 60 * SR
        pieces = [(0, 10 * SR), (20 * SR, n)]
        _, ((at0, w0), (at1, w1)) = weights_added(pieces, n, sr, 48000)
        self.assertEqual((at0, at1), (0, 19 * 48000))                                     # what was handed along: up to a second before
        self.assertEqual(float(w0[0]), 1.0)                                               # the start of the sound
        self.assertEqual(float(w1[-1]), 1.0)                                              # the end of the sound
        end, start = 10 * 48000, 48000                                                    # piece 1 begins one second into its run
        self.assertEqual(float(w0[end:].abs().max()), 0.0)
        self.assertEqual(float(w0[:end - 960].min()), 1.0)
        fall = w0[end - 960:end]
        self.assertTrue(bool((fall[1:] <= fall[:-1]).all()) and float(fall[0]) > 0.99 and float(fall[-1]) < 0.01)
        self.assertEqual(float(w1[:start].abs().max()), 0.0)
        self.assertEqual(float(w1[start + 960:].min()), 1.0)
        rise = w1[start:start + 960]
        self.assertTrue(bool((rise[1:] >= rise[:-1]).all()) and float(rise[0]) < 0.01 and float(rise[-1]) > 0.99)

    def test_a_long_sound_that_is_all_silence_has_no_piece(self):
        self.assertEqual(V.plan_pieces(quiet(40.0), SR), [])

    def test_planning_thirty_minutes_takes_well_under_ten_seconds(self):
        sr = 44100
        x = (0.05 * torch.randn(sr, generator=torch.Generator().manual_seed(5))).repeat(1800)
        start = time.perf_counter()
        pieces = V.plan_pieces(x, sr)
        took = time.perf_counter() - start
        self.assertLess(took, 10.0)
        self.assertGreater(len(pieces), 60)
        del x

    def test_very_quiet_sound_is_sound_and_is_in_a_piece(self):
        x = quiet(60.0)
        x[at(5.0):at(10.0)] = hiss(5.0, level=0.1)
        x[at(40.0):at(45.0)] = hiss(5.0, level=1.5e-5, seed=2)                         # above NOTHING, below what is silence for a level
        faint = x[at(40.0):at(45.0)].abs()
        self.assertLess(float(faint.max()), V.SILENT)
        self.assertGreater(float(faint.view(-1, 160).amax(dim=1).min()), V.NOTHING)     # every 10 ms of it
        inside = torch.zeros(len(x), dtype=torch.bool)
        for a, b in V.plan_pieces(x, SR):
            inside[a:b] = True
        self.assertTrue(bool(inside[at(40.0):at(45.0)].all()))
        self.assertTrue(bool(inside[at(5.0):at(10.0)].all()))

    def test_of_two_equally_long_silences_the_cut_is_in_the_first(self):
        x = tone_with_clicks(40.0)
        x[at(22.0):at(22.1)] = 0.0                                                       # both in the last 8 s the first piece may hold
        x[at(25.0):at(25.1)] = 0.0
        self.assertEqual(V.plan_pieces(x, SR), [(0, at(22.05)), (at(22.05), at(40.0))])

    def test_the_quietest_hundredth_of_a_second_is_the_one_with_the_least_power_not_the_lowest_peak(self):
        x = hiss(40.0, level=0.1)
        x[at(24.37):at(24.38)] *= 0.01                                                   # the least power, but a click in it
        x[at(24.37) + 80] = 0.3
        x[at(22.37):at(22.38)] = 0.06 * torch.sign(x[at(22.37):at(22.38)])               # the lowest peak, but more power
        power = lambda s: float(x[at(s):at(s + 0.01)].double().pow(2).mean())
        peak = lambda s: float(x[at(s):at(s + 0.01)].abs().max())
        self.assertLess(power(24.37), power(22.37))
        self.assertGreater(peak(24.37), peak(22.37))
        self.assertEqual(V.plan_pieces(x, SR), [(0, at(24.375)), (at(24.375), at(40.0))])

    def test_two_pieces_that_touch_cross_over_along_a_raised_cosine(self):
        n, a = 40 * SR, at(25.0537)
        _, ((at0, w0), (at1, w1)) = weights_added([(0, a), (a, n)], n, SR, 48000)
        cut = int(round(a * 48000 / SR))
        for k in (0, 120, 240, 480, 720, 840, 959):                                      # 960 samples: 20 ms at 48 kHz
            want = 0.5 * (1 - math.cos(math.pi * (k + 0.5) / 960))                       # slow at both ends, not a straight line
            self.assertAlmostEqual(float(w1[cut - at1 - 480 + k]), want, delta=1e-6, msg=k)
            self.assertAlmostEqual(float(w0[cut - at0 - 480 + k]), 1 - want, delta=1e-6, msg=k)
        self.assertAlmostEqual(float(w1[cut - at1 - 240]), 0.1468, delta=0.002)         # a straight line would be at 0.25

    def test_a_piece_is_put_at_the_nearest_sample_of_applios_rate(self):
        sr = 44100
        n, a = 40 * sr, 25 * sr + 6                                                      # 25 s and 6 samples: 1200006.53 samples at 48 kHz
        r = 48000 / sr
        total, ((at0, w0), (at1, w1)) = weights_added([(0, a), (a, n)], n, sr, 48000)
        self.assertNotEqual(round((a - sr) * r), int((a - sr) * r))                      # rounding down would land a sample early here
        self.assertEqual(at1, round((a - sr) * r))
        self.assertEqual(w0.numel(), round((a + sr) * r))
        self.assertEqual(at1 + w1.numel(), round(n * r))
        cut = round(a * r)
        self.assertAlmostEqual(float(w0[cut - at0] + w1[cut - at1]), 1.0, delta=1e-6)
        self.assertLess(float((total - 1.0).abs().max()), 1e-6)


SMALL = {"PIECE_MAX_S": 3.0, "PIECE_CONTEXT_S": 0.1, "PIECE_SEARCH_S": 0.8, "PIECE_REST_S": 0.2}     # pieces of a few seconds: the stand-in is slow
EVERY_5_S = tuple(np.arange(2.5, 95.0, 5.0))


def three_bursts():
    """8 s: sound at 0 to 2, 3 to 5 and 6 to 8 s. With the small constants: three pieces, the silence between them in none."""
    return join(hiss(2.0, seed=1), quiet(1.0), hiss(2.0, seed=2), quiet(1.0), hiss(2.0, seed=3))


class LongRunTest(WithApplio):
    """A long sound is converted in pieces, each in a run of the stand-in of its own, and put back where it was."""

    def small(self, centre=3, maximum=3.2):
        for name, value in SMALL.items():
            patch = mock.patch.object(V, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.applio.limits(centre, maximum)

    def where(self, x, k, sr=SR):
        pieces = V.plan_pieces(x, sr)
        a, b = pieces[k - 1]
        return f" for piece {k} of {len(pieces)} ({V.stamp(a / sr)}-{V.stamp(b / sr)})", len(pieces)

    def test_speech_after_half_a_minute_sits_where_it_sat_in_the_source(self):
        out, rate, _, _ = self.convert(tone_with_clicks(95.0, times=EVERY_5_S))
        off = clicks_off_ms(out, rate, EVERY_5_S)
        self.assertTrue(all(abs(v) <= 1.0 for v in off), [round(v, 1) for v in off])

    def test_the_same_holds_at_the_separators_rate_and_with_applios_other_limits(self):
        times = tuple(np.arange(0.5, 12.0, 1.0))
        for limits in ((3, 3.2), (3.8, 4.1)):
            self.small(*limits)
            out, rate, _, _ = self.convert(tone_with_clicks(12.0, sr=44100, times=times), sr=44100)
            off = clicks_off_ms(out, rate, times, sr=44100)
            self.assertTrue(all(abs(v) <= 1.0 for v in off), (limits, [round(v, 1) for v in off]))

    def test_applio_is_never_handed_more_than_thirty_seconds_at_once(self):
        x = tone_with_clicks(95.0, times=EVERY_5_S)
        self.convert(x)
        runs = self.applio.runs()
        self.assertEqual(len(runs), len(V.plan_pieces(x, SR)))
        self.assertEqual(len(runs), 4)
        self.assertTrue(all(r["samples"] / r["rate"] <= 30.01 for r in runs), [r["samples"] / r["rate"] for r in runs])
        paths = [(r["argv"][r["argv"].index("--input-path") + 1], r["argv"][r["argv"].index("--output-path") + 1]) for r in runs]
        self.assertEqual(len({p for pair in paths for p in pair}), 2 * len(runs))           # a file of its own for every run, in and out
        self.assertEqual(len({os.path.dirname(p) for pair in paths for p in pair}), 1)      # all in the one temp folder
        self.assertEqual(os.path.dirname(os.path.dirname(paths[0][0])), self.applio.temp)
        rest = lambda argv: argv[:argv.index("--input-path")] + argv[argv.index("--output-path") + 2:]
        self.assertEqual(len({json.dumps(rest(r["argv"])) for r in runs}), 1)              # all other options alike
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_a_long_sound_comes_back_as_the_stand_in_would_give_a_short_one(self):
        self.small()
        x = tone_with_clicks(10.0)
        out, rate, _, _ = self.convert(x)
        want = 0.5 * x.repeat_interleave(3)
        sounds = ((x * 32767.0).round() != 0).repeat_interleave(3)                       # where the input is exactly 0 the stand-in makes noise
        sounds[-int(0.011 * 48000):] = False
        self.assertEqual(out.shape, want.shape)
        self.assertLess(float((out - want)[sounds].abs().max()), 2e-4)
        self.assertGreater(len(self.applio.runs()), 3)

    def test_silence_between_pieces_is_not_given_to_applio_and_is_silent_in_the_result(self):
        self.small()
        x = quiet(30.0)
        x[at(2.0):at(3.0)] = voice(220, 1.0)
        x[at(25.0):at(26.0)] = voice(330, 1.0)
        out, rate, _, _ = self.convert(x)
        runs = self.applio.runs()
        self.assertEqual(len(runs), 2)
        self.assertLess(sum(r["samples"] for r in runs) / SR, 3.0)
        self.assertEqual(float(out[int(3.2 * 48000):int(24.8 * 48000)].abs().max()), 0.0)
        self.assertGreater(float(out[int(2.2 * 48000):int(2.8 * 48000)].abs().max()), 0.05)
        self.assertGreater(float(out[int(25.2 * 48000):int(25.8 * 48000)].abs().max()), 0.05)

    def test_one_scale_for_all_pieces_when_the_sound_is_above_full_scale(self):
        self.small()
        t = torch.arange(10 * SR, dtype=torch.float64) / SR
        x = (torch.where(t < 2.0, 2.0, 0.5) * torch.sin(2 * math.pi * 220 * t)).float()
        out, _, _, _ = self.convert(x)
        self.assertAlmostEqual(float(out[int(0.2 * 48000):int(1.8 * 48000)].abs().max()), 0.5, delta=0.01)
        self.assertAlmostEqual(float(out[int(3.0 * 48000):int(9.5 * 48000)].abs().max()), 0.125, delta=0.01)
        self.assertGreater(len(self.applio.runs()), 3)                                   # and it was cut

    def test_a_piece_applio_wrote_nothing_for_stops_and_names_the_piece(self):
        self.small()
        x = tone_with_clicks(10.0)
        for mode, k, want in (("nth:2:nothing", 2, "BFS Voice Convert: Applio wrote no sound{where} (it ended with code 0 after"),
                              ("nth:2:garbage", 2, "BFS Voice Convert: Applio wrote no sound{where} (it ended with code 0 after"),
                              ("nth:2:short", 2, " s given{where}. Its last lines:\n"),
                              ("nth:3:silent", 3, "BFS Voice Convert: Applio wrote silence for speech{where}. Its last lines:\n"),
                              ("nth:2:no_index", 2, "BFS Voice Convert: Applio could not read the index file and would have converted without it. Its last lines:\n"),
                              ("nth:2:rate", 2, "BFS Voice Convert: Applio wrote piece 2 at 40000 Hz and the first one at 48000 Hz. Its last lines:\n")):
            self.applio.mode(mode)
            where, count = self.where(x, k)
            self.assertGreater(count, k)
            text = message(self, self.convert, x)
            self.assertIn(want.format(where=where), text, mode)
            if mode == "nth:2:short":
                self.assertTrue(text.startswith("BFS Voice Convert: Applio wrote 1."), text)
            self.assertIn("inferred successfully", text.split("Its last lines:\n")[1], mode)
            self.assertEqual(len(self.applio.runs()), k, mode)
            self.assertEqual(self.applio.left_in_temp(), [], mode)

    def clock(self, run_takes, hangs=0):
        """A stand-in over the clock, so that nothing hangs on the machine's speed: every run of the stand-in has taken
        `run_takes` seconds once it has ended, and the `hangs`-th run, still going and noted in runs.jsonl, 1000 s from
        the second time it is looked at. -> the programs started, and the seconds each run was given."""
        started, limits, looks = [], [], []
        real_popen, real_run = V.subprocess.Popen, V.run_program
        noted = os.path.join(self.applio.folder, "runs.jsonl")

        def popen(*args, **kw):
            started.append(real_popen(*args, **kw))
            return started[-1]

        def now():
            ended = sum(1 for program in started if program.poll() is not None)
            hanging = bool(hangs) and len(started) == hangs and started[-1].poll() is None and os.path.exists(noted)
            if hanging:
                with open(noted, encoding="utf-8") as fh:
                    hanging = fh.read().count("\n") >= hangs
            looks.append(hanging)
            return run_takes * ended + (1000.0 if hanging and looks.count(True) > 1 else 0.0)

        def run(argv, cwd, env, max_seconds, *args, **kwargs):
            limits.append(max_seconds)
            return real_run(argv, cwd, env, max_seconds, *args, **kwargs)

        for patch in (mock.patch.object(V.subprocess, "Popen", popen), mock.patch.object(V, "_now", now), mock.patch.object(V, "run_program", run)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(lambda: [program.kill() for program in started if program.poll() is None])
        return started, limits

    def test_max_minutes_is_for_the_whole_conversion_not_for_each_piece(self):
        self.small()
        self.applio.mode("nth:3:hang")
        x = three_bursts()
        self.assertEqual(len(V.plan_pieces(x, SR)), 3)
        started, limits = self.clock(run_takes=50.0, hangs=3)
        text = message(self, self.convert, x, max_seconds=120.0)
        self.assertEqual(limits, [120.0, 70.0, 20.0])                                    # what is left of the one clock, not 120 s for every run
        self.assertTrue(text.startswith("BFS Voice Convert: stopped after 2 minutes (max_minutes), at piece 3 of 3. Applio was ended. Its last lines:\n"), text)
        self.assertEqual(len(self.applio.runs()), 3)
        self.assertEqual(len(started), 3)
        self.assertTrue(all(program.poll() is not None for program in started))
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_no_run_is_started_when_no_time_is_left(self):
        self.small()
        started, limits = self.clock(run_takes=60.0)
        text = message(self, self.convert, three_bursts(), max_seconds=120.0)
        self.assertEqual(limits, [120.0, 60.0])
        self.assertTrue(text.startswith("BFS Voice Convert: stopped after 2 minutes (max_minutes), at piece 3 of 3."), text)
        self.assertEqual(len(self.applio.runs()), 2)
        self.assertEqual(len(started), 2)
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_the_console_names_every_piece_as_it_is_started(self):
        self.small()

        def run_piece(x, rate, found, work, k, pieces, whole_rate, **kwargs):           # no program: the console is what is looked at
            return torch.zeros(int(round(x.numel() * 48000 / rate))), 48000, []

        x = three_bursts()
        pieces = V.plan_pieces(x, SR)
        with mock.patch.object(V, "run_piece", run_piece):
            self.convert(x)
            said = [line for line in self.out.getvalue().splitlines() if line.startswith("[BFSNodes] Voice Convert: piece ")]
            self.assertEqual(said, [f"[BFSNodes] Voice Convert: piece {k} of 3 ({V.stamp(a / SR)}-{V.stamp(b / SR)})" for k, (a, b) in enumerate(pieces, 1)])
            self.convert(join(quiet(0.5), voice(220, 1.0), quiet(0.5)))                  # one piece: no such line
        self.assertEqual(len([line for line in self.out.getvalue().splitlines() if "Voice Convert: piece " in line]), 3)

    def test_a_long_sound_that_is_all_silence_comes_back_silent_without_a_run(self):
        out, rate, lines, took = self.convert(quiet(40.0))
        self.assertTrue(torch.equal(out, torch.zeros(at(40.0))))
        self.assertEqual((rate, lines, took), (SR, [], 0.0))
        self.assertEqual(self.applio.runs(), [])
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_cancelling_between_two_pieces_starts_no_further_run(self):
        self.small()

        class Interrupted(BaseException):
            pass

        ended = []
        real = V.run_program

        def run(*args, **kwargs):
            got = real(*args, **kwargs)
            ended.append(1)
            return got

        def check():
            if ended:
                raise Interrupted()

        with mock.patch.object(V, "run_program", run), mock.patch.object(V, "_check_interrupt", check):
            with self.assertRaises(Interrupted):
                self.convert(three_bursts())
        self.assertEqual(len(self.applio.runs()), 1)
        self.assertEqual(self.applio.left_in_temp(), [])

    def test_a_sound_of_up_to_thirty_seconds_is_handed_over_whole_exactly_as_before(self):
        x = join(quiet(0.5), voice(220, 1.0), quiet(0.5))
        out, rate, _, _ = self.convert(x)
        runs = self.applio.runs()
        self.assertEqual(len(runs), 1)
        self.assertEqual(self.applio.seen()["samples"], len(x))
        self.assertGreater(float((out[:24000] != 0).float().mean()), 0.9)               # no fade: the stand-in's noise from the first sample
        self.assertGreater(float((out[-24000:-480] != 0).float().mean()), 0.9)
        got, _ = self.applio.call(x)
        whole = torch.nn.functional.pad(torch.from_numpy(got / 32768.0).float(), (0, len(x) * 3 - len(got)))
        self.assertTrue(torch.equal(out, whole))                                         # the one run's sound, made up at its end


# ================================================================ where Applio is: set on the server, never in a workflow

SETTING = "BFS_APPLIO_FOLDER"


class WhereApplioIsTest(WithApplio):
    node = ConvertNodeTest.node

    def test_applio_is_looked_for_where_the_server_says(self):
        folder = self.applio.folder                                                       # a full path on this machine
        for posix in (True, False):
            self.assertEqual(V.applio_place({SETTING: folder}, posix), (folder, "set by BFS_APPLIO_FOLDER"), posix)
            self.assertEqual(V.applio_place({SETTING: f'  "{folder}" '}, posix)[0], folder, posix)      # quotes and spaces around it go
            self.assertEqual(V.applio_place({SETTING: f"'{folder}'"}, posix)[0], folder, posix)
        home = os.path.join("~", "applio")
        self.assertEqual(V.applio_place({SETTING: home}, os.name == "posix")[0], os.path.normpath(os.path.expanduser(home)))
        with mock.patch.dict(os.environ, {SETTING: folder}):
            self.assertEqual(V.applio_place()[0], folder)                                 # read from the environment when it runs
        with mock.patch.dict(os.environ, {SETTING: os.path.join(self.applio.root, "other")}):
            self.assertEqual(V.applio_place()[0], os.path.join(self.applio.root, "other"))

    def test_with_nothing_set_the_built_in_place_is_used_on_linux_and_the_run_stops_on_windows(self):
        for environ in ({}, {SETTING: ""}, {SETTING: "  "}, {"OTHER": "/x"}):
            folder, where = V.applio_place(environ, True)
            self.assertEqual(folder, "/workspace/vc_test/applio")
            self.assertEqual(where, "the built-in place; set BFS_APPLIO_FOLDER to use another")
            self.assertEqual(message(self, V.applio_place, environ, False),
                             "BFS Voice Convert: where Applio is installed is not set. Set the environment variable BFS_APPLIO_FOLDER "
                             "to the folder Applio is installed in (the one with core.py), then start ComfyUI again.")

    def test_a_setting_that_is_no_full_path_stops(self):
        for value in ("applio", "./applio", "..\\x", os.path.join("..", "x")):
            for posix in (True, False):
                self.assertEqual(message(self, V.applio_place, {SETTING: value}, posix),
                                 f"BFS Voice Convert: BFS_APPLIO_FOLDER ('{value}') must be the full path of the folder Applio is installed in.")
        with mock.patch.dict(os.environ, {SETTING: "applio"}):
            self.assertIn("must be the full path", message(self, self.node, voice(220, 0.5)))
            self.assertIn("must be the full path", V.BFSVoiceConvert.VALIDATE_INPUTS(voice="", voice_file="", index_rate=0.5))
        self.assertIsNone(self.applio.seen())

    def test_two_dots_in_the_setting_are_taken_out_and_links_are_followed(self):
        a = self.applio
        x = join(quiet(0.3), voice(220, 1.0), quiet(0.3))
        with mock.patch.dict(os.environ, {SETTING: os.path.join(a.logs, "..")}):
            self.assertEqual(V.applio_place()[0], a.folder)
            _, report = self.node(x)
        self.assertIn(f"Applio in '{a.folder}' (set by BFS_APPLIO_FOLDER).", report)
        self.assertEqual(os.path.normcase(a.seen()["cwd"]), os.path.normcase(a.folder))
        link = os.path.join(a.root, "link_to_applio")
        try:
            os.symlink(a.folder, link, target_is_directory=True)
        except (OSError, NotImplementedError) as e:
            print(f"no link could be made here, that part is not tried: {e}", file=sys.__stderr__)
            return
        a.mode("ok")
        with mock.patch.dict(os.environ, {SETTING: link}):
            self.assertEqual(V.applio_place()[0], link)                                   # followed as the system gives it, not compared
            _, report = self.node(x)
        self.assertIn(f"Applio in '{link}' (set by BFS_APPLIO_FOLDER).", report)
        self.assertEqual(os.path.realpath(a.seen()["cwd"]), os.path.realpath(a.folder))

    def test_nothing_typed_in_a_workflow_leads_out_of_the_folder(self):
        a = self.applio
        b = Applio(self, voices=("carl",))                                                # another Applio with a voice of its own
        carl = os.path.join(b.logs, "carl")
        pth = os.path.join(carl, "carl_150e_19800s.pth")
        x = join(quiet(0.3), voice(220, 1.0), quiet(0.3))
        cases = [{"voice": v} for v in ("..", os.path.relpath(carl, a.logs), "a/b", "C:x", carl, b.folder, "carl")]
        cases += [{"voice": "anna", "voice_file": f} for f in ("..", os.path.relpath(pth, os.path.join(a.logs, "anna")), "a/b", "C:x", pth)]
        for given in cases:
            text = message(self, self.node, x, **given)
            self.assertIn("is not in", text, given)
            self.assertIn(a.logs, text, given)
            rest = text
            for typed in given.values():
                rest = rest.replace(typed, "")
            self.assertNotIn(b.root, rest, given)                                       # no folder outside the server's Applio is named
            self.assertIn("is not in", V.BFSVoiceConvert.VALIDATE_INPUTS(**{"voice": "", "voice_file": "", "index_rate": 0.5, **given}), given)
        with self.assertRaises(TypeError):                                              # and there is no input that names a folder
            V.BFSVoiceConvert().convert(audio(x), "", "", "semitones", 0.0, 0, 0.5, 0.33, 10, applio_folder=b.folder)
        with self.assertRaises(TypeError):
            V.BFSVoiceConvert.VALIDATE_INPUTS(voice="", voice_file="", index_rate=0.5, applio_folder=b.folder)
        changed = V.BFSVoiceConvert.IS_CHANGED
        self.assertEqual(changed(voice="", voice_file="", index_rate=0.5, applio_folder=b.folder), changed(voice="", voice_file="", index_rate=0.5))
        self.assertIn("anna_150e_19800s.pth", changed(voice="", voice_file="", index_rate=0.5))
        self.assertEqual(b.runs(), [])
        self.assertIsNone(b.seen())
        self.assertIsNone(a.seen())

    def test_the_check_before_the_run_looks_only_into_the_servers_applio(self):
        a = self.applio
        Applio(self, voices=("carl",))                                                    # carl is there, but in another Applio
        check = V.BFSVoiceConvert.VALIDATE_INPUTS
        self.assertEqual(check(voice="carl", voice_file="", index_rate=0.5), f"BFS Voice Convert: the voice 'carl' is not in '{a.logs}'. There: anna.")
        empty = os.path.join(a.root, "empty")
        os.makedirs(empty)
        with mock.patch.dict(os.environ, {SETTING: empty}):
            self.assertEqual(check(voice="", voice_file="", index_rate=0.5),
                             f"BFS Voice Convert: there is no Applio in '{empty}' (no core.py). Set the environment variable BFS_APPLIO_FOLDER "
                             "to the folder Applio is installed in, then start ComfyUI again.")

    def test_the_report_names_the_folder_and_where_it_comes_from(self):
        _, report = self.node(join(quiet(0.3), voice(220, 1.0), quiet(0.3)))
        self.assertEqual(report.splitlines()[1], f"Applio in '{self.applio.folder}' (set by BFS_APPLIO_FOLDER).")

    def nothing_set_and_no_built_in_place(self):
        """The setting is not there, on a system without the built-in place (Windows), whatever system runs the test."""
        real = V.applio_place
        for patch in (mock.patch.dict(os.environ), mock.patch.object(V, "applio_place", lambda environ=None, posix=None: real(environ, False))):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop(SETTING, None)

    def test_the_check_before_the_run_says_that_where_applio_is_is_not_set(self):
        self.nothing_set_and_no_built_in_place()
        self.assertEqual(V.BFSVoiceConvert.VALIDATE_INPUTS(voice="", voice_file="", index_rate=0.5),
                         "BFS Voice Convert: where Applio is installed is not set. Set the environment variable BFS_APPLIO_FOLDER "
                         "to the folder Applio is installed in (the one with core.py), then start ComfyUI again.")

    def test_a_silent_sound_needs_no_applio(self):
        self.nothing_set_and_no_built_in_place()
        out, report = self.node(torch.zeros(2, SR))
        self.assertIn("nothing to convert", report)
        self.assertEqual((out["waveform"].shape, float(out["waveform"].abs().max())), ((1, 1, SR), 0.0))
        self.assertIn("where Applio is installed is not set", message(self, self.node, voice(220, 0.5)))     # a sound does need it
        self.assertIsNone(self.applio.seen())


class JoinGapsTest(unittest.TestCase):
    def test_the_new_voice_comes_in_and_goes_out_with_the_fades_of_the_pick(self):
        s = Scene(converted_sr=SR)                                                         # no resampling: the sum holds to the sample
        out, _ = s.join()
        mask = s.pick["mask"]
        on = mask > 0.5
        gain = s.pick["level"] / float(s.converted[on].double().pow(2).mean().sqrt())
        want = s.converted * mask * gain
        self.assertTrue(torch.allclose(s.new_voice(out)[0], want, atol=1e-6))
        fading = (mask > 0) & (mask < 0.5)
        self.assertGreater(int(fading.sum()), 300)                                         # there are fades,
        self.assertGreater(float(want[fading].abs().max()), 0.001)                         # and the new voice sounds in them

    def test_the_node_takes_one_converted_sound_at_a_time(self):
        s = Scene()
        rest = {"waveform": s.rest[None], "sample_rate": s.sr}
        two = {"waveform": s.converted[None, None].repeat(2, 1, 1), "sample_rate": s.converted_sr}
        text = message(self, V.BFSVoiceJoin().join, converted=two, pick=s.pick, rest=rest, voice_gain_db=0.0, background_gain_db=0.0)
        self.assertEqual(text, "BFS Voice Join takes one sound at a time; this is a batch of 2.")

    def test_with_nothing_picked_a_sound_above_full_scale_is_still_turned_down_and_the_report_says_only_that(self):
        s = Scene(settings={"pitch_low_hz": 600.0, "pitch_high_hz": 1000.0})
        loud = 1.25 * s.rest / s.rest.abs().max()
        out, report = s.join(rest=loud, background=None, background_rate=None)
        self.assertAlmostEqual(float(out.abs().max()), 1.0, delta=1e-6)
        self.assertEqual(report, "BFS Voice Join: Nothing was picked: the sound is rest and background, without a new voice. "
                                 "The whole sound was turned down by 1.9 dB to stay under full scale.")
        barely = (1.0 + 2e-7) * s.rest / s.rest.abs().max()
        self.assertIn("turned down by less than 0.1 dB", s.join(rest=barely, background=None, background_rate=None)[1])


# ================================================================ what the first review's own planted bugs still got past

class PickGapsTest(unittest.TestCase):
    def test_the_voice_level_is_where_most_of_the_voice_lies_below_and_pauses_are_measured_from_it(self):
        sounding = lambda db, silence_db: int(V.sounding_steps(np.array(db, dtype=np.float64), silence_db).sum())
        # 90 steps of voice and 10 quieter ones: the level is that of the 90, so 10 dB below it the quieter ones are a pause
        self.assertEqual(sounding([-20.0] * 90 + [-35.0] * 10 + [-70.0] * 100, 10.0), 90)
        # four loud peaks do not make the rest of the voice a pause: everything within 30 dB of them is voice
        self.assertEqual(sounding([-10.0] * 4 + [-25.0] * 96 + [-70.0] * 100, 10.0), 100)
        # a quiet recording: whatever is below -60 dB is no sound, however low silence_db would reach
        self.assertEqual(sounding([-45.0] * 50 + [-62.0] * 50 + [-90.0] * 100, 35.0), 50)
        # and one whose loudest moments are below -50 dB holds no voice at all
        self.assertEqual(sounding([-55.0] * 50 + [-90.0] * 150, 35.0), 0)

    def test_a_group_is_shown_with_the_range_most_of_it_lies_in_not_with_its_extremes(self):
        hz = np.concatenate([np.zeros(20), np.linspace(200.0, 240.0, 101), np.zeros(20)]).astype(np.float32)   # one voice gliding up
        groups, value = V.pitch_groups(V.find_runs(hz, 60.0, 1000.0), hz)
        self.assertEqual((len(groups), value), (1, 0.0))
        middle, low, high, seconds = groups[0]
        self.assertEqual((round(middle), round(low), round(high), round(seconds, 2)), (220, 204, 236, 1.01))   # not 200 to 240

    def test_runs_of_one_kind_close_together_are_one_line_of_the_list(self):
        near = pick(join(quiet(0.3), voice(220, 1.0), quiet(0.3), voice(220, 1.0), quiet(0.3)))["pick"]["stretches"]
        self.assertEqual(len(near), 1)
        self.assertAlmostEqual(near[0][0], 0.3, delta=0.03)
        self.assertAlmostEqual(near[0][1], 2.6, delta=0.03)
        far = pick(join(quiet(0.3), voice(220, 1.0), quiet(0.7), voice(220, 1.0), quiet(0.3)))["pick"]["stretches"]
        self.assertEqual([entry[3] for entry in far], ["picked", "picked"])

    def test_two_picked_stretches_with_sound_between_them_meet_in_the_middle_and_do_not_overlap(self):
        hz = np.array([0.0] * 50 + [220.0] * 100 + [0.0] * 62 + [220.0] * 100 + [0.0] * 50, dtype=np.float32)
        db = np.array([-80.0] * 50 + [-20.0] * 100 + [-40.0] * 62 + [-20.0] * 100 + [-80.0] * 50)      # 0.62 s of noise between two words
        sounding = V.sounding_steps(db, 35.0)
        runs = V.find_runs(hz, 60.0, 1000.0)
        self.assertEqual([r["kind"] for r in runs], ["picked", "picked"])
        self.assertEqual(V.pick_stretches(runs, db, sounding), [(45, 181), (181, 322)])

    def test_the_node_takes_a_sound_without_a_channel_and_settings_in_lists(self):
        x = join(quiet(0.3), voice(220, 1.0), quiet(0.3))
        plain = V.BFSVoicePick().pick(audio(x), 60.0, 1000.0, 35.0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            flat = V.BFSVoicePick().pick({"waveform": x, "sample_rate": SR}, [60.0], [1000.0], [35.0])     # [samples]; ComfyUI's lists
        self.assertEqual(flat[0]["waveform"].shape, (1, 1, len(x)))
        self.assertTrue(torch.equal(flat[0]["waveform"], plain[0]["waveform"]))
        self.assertTrue(torch.equal(flat[1]["waveform"], plain[1]["waveform"]))
        self.assertEqual(flat[3], plain[3])
        self.assertEqual(out.getvalue().count("\n"), 1)                          # one line in the console, and it says what was picked
        self.assertRegex(out.getvalue(), r"^\[BFSNodes\] Voice Pick: Picked: 1\.\d s in 1 stretch")

    def test_the_rate_in_the_pick_is_a_whole_number_when_the_rate_is(self):
        x = join(quiet(0.3), voice(220, 0.5), quiet(0.3))
        self.assertIs(type(pick(x, 16000.0)["pick"]["sample_rate"]), int)
        self.assertEqual(pick(x, 16000.0)["pick"]["sample_rate"], 16000)
        self.assertEqual(pick(resampled(x, SR, 22050), 22050.5)["pick"]["sample_rate"], 22050.5)

    def test_a_weak_fundamental_under_a_strong_octave_is_still_the_pitch(self):
        t = torch.arange(SR, dtype=torch.float64) / SR
        x = (0.2 * (torch.sin(2 * math.pi * 240 * t) + 0.3 * torch.sin(2 * math.pi * 120 * t))).float()
        hz = pitched(V.track_pitch(x, SR))
        self.assertGreater(len(hz), 90)
        self.assertAlmostEqual(float(np.median(hz)) / 120, 1.0, delta=0.02)      # not 240: its dip is there, but it is not deep

    def test_no_pitch_outside_60_to_1000_hz_is_ever_handed_on(self):
        t = torch.arange(SR, dtype=torch.float64) / SR
        for f0 in (1020, 1040, 1060, 57, 58, 59):
            hz = pitched(V.track_pitch((0.2 * torch.sin(2 * math.pi * f0 * t)).float(), SR))
            self.assertEqual(int(((hz > 1000.0) | (hz < 60.0)).sum()), 0, f0)

    def test_a_step_exactly_at_the_pause_threshold_is_a_pause(self):
        db = np.array([-20.0] * 90 + [-55.0] * 10 + [-90.0] * 100)                 # the voice at -20 dB, silence_db 35: the threshold is -55
        self.assertEqual(int(V.sounding_steps(db, 35.0).sum()), 90)
        db[90:100] = -54.99                                                       # just above it
        self.assertEqual(int(V.sounding_steps(db, 35.0).sum()), 100)

    def test_the_seconds_of_a_group_count_only_its_steps_with_a_pitch(self):
        hz = [0.0] * 20 + [220.0] * 100 + [0.0] * 10 + [220.0] * 100 + [0.0] * 20  # one run of 2.1 s over a gap of 0.1 s without pitch
        r = given(hz, [-20.0 if v else -80.0 for v in hz])
        self.assertEqual(len(r["pick"]["stretches"]), 1)
        self.assertIn("One group of pitch: around 220 Hz (220 to 220, 2.0 s).", r["report"])

    def test_the_lines_of_the_groups_show_each_range_from_low_to_high_and_the_seconds_of_the_group(self):
        runs, hz = stepped((220, 100))

        def report(groups, value):                                                # the groups as given: only how they are written is looked at
            with mock.patch.object(V, "pitch_groups", lambda runs_, hz_: (groups, value)):
                return V.pick_report(seconds=9.0, runs=runs, hz=hz, listed=[], picked_s=1.0, stretches=1, low=60.0, high=1000.0)

        self.assertIn("\nTwo groups of pitch: around 120 Hz (110 to 130, 2.0 s) and around 330 Hz (300 to 360, 1.5 s). "
                      "To pick only the lower one set pitch_high_hz to 200; only the higher one: pitch_low_hz 200.\n",
                      report([(120.0, 110.0, 130.0, 2.0), (330.0, 300.0, 360.0, 1.5)], 200.0))
        self.assertIn("\nOne group of pitch: around 220 Hz (204 to 236, 1.0 s).\n", report([(220.0, 204.0, 236.0, 1.0)], 0.0))


# ================================================================ what the third review found

def group_lines(*parts):
    """What the report says about the groups of pitch, for runs given as (Hz, steps): one line, or two."""
    runs, hz = stepped(*parts)
    report = V.pick_report(seconds=len(hz) / 100, runs=runs, hz=hz, listed=[], picked_s=0.0, stretches=0, low=60.0, high=1000.0).splitlines()
    first = next(k for k, line in enumerate(report) if "of pitch:" in line)
    return report[first:report.index("", first)]


def caution(seconds, value):
    return (f"The smaller group holds only {seconds} s. In the chart above two voices show as two heaps with little or nothing in the lines "
            f"between them: if {value} Hz does not lie in those lines, set a value that does. One heap that only thins out towards one end is one voice.")


class SmallGroupTest(unittest.TestCase):
    """Two voices less than 8 semitones apart are too close for the proposal: its value can lie inside one of them.
    The rule stays; the report says how to see it."""

    def test_a_group_of_less_than_a_tenth_of_the_speech_gets_a_word_of_caution_that_points_at_the_chart(self):
        low, high = [(float(f0), 100) for f0 in np.geomspace(80, 96, 60)], [(float(f0), 100) for f0 in np.geomspace(120, 144, 10)]
        self.assertEqual(group_lines(*low, *high), [                                    # 60 s and 10 s, 7 semitones apart, nothing between 96 and 120 Hz
            "Two groups of pitch: around 89 Hz (81 to 120, 67.0 s) and around 141 Hz (138 to 144, 3.0 s). "
            "To pick only the lower one set pitch_high_hz to 137; only the higher one: pitch_low_hz 137.",      # 137 lies inside the second voice
            caution("3.0", 137)])
        runs, hz = stepped(*low, *high)
        report = V.pick_report(seconds=len(hz) / 100, runs=runs, hz=hz, listed=[], picked_s=0.0, stretches=0, low=60.0, high=1000.0)
        self.assertRegex(report, r"\n\s+98 to\s+110 Hz\s+0\.0 s\n")                      # the chart shows where the two voices part: a line with nothing in it
        self.assertRegex(report, r"\n\s+123 to\s+139 Hz\s+#+\s+6\.0 s\n")                # and that 137 Hz lies in a line that holds speech
        low, high = [(float(f0), 100) for f0 in np.geomspace(80, 96, 10)], [(float(f0), 100) for f0 in np.geomspace(120, 144, 60)]
        self.assertEqual(group_lines(*low, *high), [                                    # the other way round
            "Two groups of pitch: around 82 Hz (80 to 85, 4.0 s) and around 130 Hz (120 to 141, 66.0 s). "
            "To pick only the lower one set pitch_high_hz to 86; only the higher one: pitch_low_hz 86.",
            caution("4.0", 86)])

    def test_a_tenth_of_the_speech_and_more_gets_no_such_word(self):
        self.assertEqual(len(group_lines((120, 900), (330, 100))), 1)                    # a tenth, to the step
        self.assertEqual(group_lines((120, 901), (330, 100))[1], caution("1.0", 200))    # one step less than a tenth
        self.assertEqual(len(group_lines((120, 500), (330, 500))), 1)
        self.assertEqual(group_lines((120, 500), (160, 500)), ["One group of pitch: around 140 Hz (120 to 160, 10.0 s)."])
        x, _ = turns()
        self.assertNotIn("The smaller group", pick(x)["report"])

    def test_the_word_of_caution_stands_under_the_line_it_belongs_to_in_the_report_of_a_sound(self):
        lines = pick(join(*moving(80, 120, 40), voice(330, 1.5), quiet(0.4)))["report"].splitlines()      # 40 s and 1.5 s
        k = next(i for i, line in enumerate(lines) if line.startswith("Two groups of pitch"))
        self.assertRegex(lines[k + 1], r"^The smaller group holds only 1\.[45] s\. In the chart above two voices show as two heaps .* if 200 Hz does not lie in those lines")
        self.assertEqual(lines[k + 2:k + 4], ["", "Stretches (start-end, middle pitch):"])


class WholeHzTest(unittest.TestCase):
    """The value the report proposes is one the two pitch widgets hold: a whole number of Hz."""

    def test_the_two_pitch_widgets_are_told_to_hold_whole_hz(self):
        req = V.BFSVoicePick.INPUT_TYPES()["required"]
        for name in ("pitch_low_hz", "pitch_high_hz"):
            opts = req[name][1]
            self.assertEqual((opts["step"], opts["round"]), (5.0, 1.0), name)           # said outright: left out, a frontend takes it from the step
            for key in ("default", "min", "max"):
                self.assertEqual(opts[key], round(opts[key]), (name, key))

    def test_the_value_is_a_whole_number_also_where_the_runs_lie_a_hair_apart(self):
        ladder = [(float(f0), 100) for f0 in np.geomspace(120, 330, 400)]                # 17.5 semitones without a gap: neighbours 0.3 to 0.8 Hz apart
        runs, hz = stepped(*ladder)
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 198.0)                                                   # between runs at 197.74 and 198.24 Hz
        self.assertEqual([round(g[3], 2) for g in groups], [198.0, 202.0])
        self.assertIn("To pick only the lower one set pitch_high_hz to 198; only the higher one: pitch_low_hz 198.", group_lines(*ladder)[0])

    def test_runs_without_a_whole_number_of_hz_between_them_are_not_parted(self):
        # 190.2, 190.6 and 190.8 Hz lie 8 semitones above 120 Hz, the first a hair under, the others a hair over:
        # only the places above 190.2 part two groups, and no whole number lies in them
        self.assertEqual(V.pitch_groups(*stepped((120, 3000), (190.2, 300), (190.6, 100), (190.8, 100)))[1], 0.0)
        runs, hz = stepped((120, 3000), (190.2, 300), (190.6, 100), (191.2, 100))        # 191 lies between the last two
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 191.0)
        self.assertEqual([round(g[3], 2) for g in groups], [34.0, 1.0])

    def test_the_value_is_the_whole_number_between_also_when_the_middle_of_the_gap_rounds_onto_a_run(self):
        runs, hz = stepped((120, 100), (121.001, 200), (190.6, 300))                     # the one place is between 120 and 121.001; their middle, 120.4995, rounds to 120
        groups, value = parts_exactly(self, runs, hz)
        self.assertEqual(value, 121.0)
        self.assertEqual([round(g[3], 2) for g in groups], [1.0, 5.0])

    def test_whatever_the_runs_the_value_is_whole_parts_them_exactly_and_is_printed_as_it_is(self):
        rng = np.random.default_rng(5)
        two = 0
        for k in range(120):
            if k % 2:                                                                    # one voice over a wide range, its runs a hair apart
                low = float(rng.uniform(80, 220))
                parts = [(float(f0), int(rng.choice([30, 100])))
                         for f0 in np.geomspace(low, low * 2 ** (float(rng.uniform(12, 20)) / 12), int(rng.integers(150, 400)))]
            else:                                                                        # two heaps of runs a hair apart, 6 to 14 semitones from each other
                low = float(rng.uniform(80, 330))
                high = low * 2 ** (float(rng.uniform(6, 14)) / 12)
                parts = [(f0 * (1 + i * float(rng.choice([1e-5, 1e-4, 1e-3]))), int(rng.choice([50, 100, 150])))
                         for f0 in (low, high) for i in range(int(rng.integers(2, 30)))]
            runs, hz = stepped(*parts)
            groups, value = V.pitch_groups(runs, hz)
            if len(groups) == 1:
                self.assertEqual(value, 0.0, k)
                continue
            two += 1
            parts_exactly(self, runs, hz)
            self.assertEqual(value, int(value), k)
            self.assertEqual(float(f"{value:g}"), value, k)                              # as the report prints it
            self.assertTrue(60 < value < 1000, k)                                        # inside what the widgets take
        self.assertGreater(two, 60)


def kinds_run_by_run(hz, low, high):
    """The runs of find_runs, and the kinds they must have, worked out the slow way: every run judged by what its two
    neighbours were, round after round until nothing changes."""
    runs = V.find_runs(hz, low, high)
    kinds = ["picked" if low <= r["hz"] <= high else "left" for r in runs]
    for _ in range(len(runs)):
        were = list(kinds)
        for k in range(1, len(runs) - 1):
            short = runs[k]["end"] - runs[k]["start"] < 30                                               # under 0.3 s
            close = runs[k]["start"] - runs[k - 1]["end"] <= 15 and runs[k + 1]["start"] - runs[k]["end"] <= 15
            if short and close and were[k - 1] == were[k + 1] != were[k]:
                kinds[k] = were[k - 1]
        if kinds == were:
            break
    return runs, kinds


class ChainRoundsTest(unittest.TestCase):
    """The chains of short runs are settled all at once in every round: the same result, in a fraction of the time."""

    def test_the_kinds_are_those_of_judging_every_run_by_what_its_neighbours_were(self):
        rng = np.random.default_rng(11)
        took = 0
        for _ in range(400):
            parts = []
            for _ in range(int(rng.integers(3, 60))):
                parts.append(np.full(int(rng.choice([8, 12, 20, 29, 30, 31, 60])), float(rng.choice([120.0, 330.0]))))
                parts.append(np.zeros(int(rng.choice([0, 0, 0, 5, 14, 15, 16]))))
            hz = np.concatenate(parts).astype(np.float32)
            runs, kinds = kinds_run_by_run(hz, 60.0, 200.0)
            self.assertEqual([r["kind"] for r in runs], kinds)
            took += sum(1 for r, kind in zip(runs, kinds) if (kind == "picked") != (r["hz"] <= 200.0))
        self.assertGreater(took, 1000)                                                   # and many runs did take their neighbours' kind

    def test_half_an_hour_of_short_runs_in_one_chain_is_settled_in_well_under_ten_seconds(self):
        hz = np.repeat(np.where(np.arange(22500) % 2 == 0, 120.0, 330.0), 8).astype(np.float32)     # 0.08 s at 120 Hz, 0.08 s at 330 Hz, and so on
        start = time.perf_counter()
        runs = V.find_runs(hz, 60.0, 200.0)
        took = time.perf_counter() - start
        self.assertLess(took, 10.0)
        self.assertEqual("".join(r["kind"][0] for r in runs), "p" * 11250 + "l" * 11250)             # settled from both ends: the kind changes once, in the middle


def sound_weights(x, sr, to=48000):
    """The pieces of a sound, and the added weights of all pieces at every sample of the result that holds sound."""
    pieces = V.plan_pieces(x, sr)
    total, _ = weights_added(pieces, len(x), sr, to)
    source = torch.clamp((torch.arange(len(total)).double() * sr / to).floor().long(), max=len(x) - 1)
    return pieces, total[(x.abs() > V.NOTHING)[source]]


class PieceEndsTest(unittest.TestCase):
    """An end of a piece that does not meet the next one keeps its tenth of a second of silence, so its fade never
    lies on sound, however little of that silence the place looked at holds."""

    def test_a_silence_that_reaches_past_the_place_looked_at_brings_no_fade_onto_sound(self):
        # the place to cut is looked for from 20 s to 27.9 s after a piece begins; the quietest 10 ms are put where the test knows them
        late = join(hiss(27.99), quiet(12.01), hiss(10.0, seed=2))                       # the sound ends at 27.99 s: with its 0.1 s of silence more than a piece holds
        late[at(24.37):at(24.38)] *= 0.01
        early = join(hiss(15.0), quiet(5.01), hiss(29.99, seed=2))                       # a silence from 15 to 20.01 s: only its last 10 ms are looked at
        early[at(44.37):at(44.38)] *= 0.01
        short = join(hiss(19.86), quiet(0.15), hiss(29.99, seed=2))                      # a silence of 0.15 s, only its last 10 ms looked at
        short[at(44.37):at(44.38)] *= 0.01
        for name, x, wanted in (("late", late, [(0, at(24.375)), (at(24.375), at(50.0))]),
                                ("early", early, [(0, at(15.1)), (at(19.91), at(44.375)), (at(44.375), at(50.0))]),
                                ("short", short, [(0, at(20.005)), (at(20.005), at(44.375)), (at(44.375), at(50.0))])):
            pieces, weights = sound_weights(x, SR)
            self.assertEqual(pieces, wanted, name)
            self.assertLess(float((weights - 1.0).abs().max()), 1e-6, name)             # every sample of sound at full weight

    def test_two_pieces_meet_where_the_silence_is_no_longer_than_two_tenths_of_a_second(self):
        for seconds, first_ends, next_begins in ((0.15, 25.075, 25.075), (0.20, 25.1, 25.1), (0.21, 25.1, 25.11)):
            x = tone_with_clicks(40.0)
            x[at(25.0):at(25.0 + seconds)] = 0.0
            self.assertEqual(V.plan_pieces(x, SR), [(0, at(first_ends)), (at(next_begins), at(40.0))], seconds)

    def test_every_end_that_does_not_meet_the_next_piece_lies_a_tenth_of_a_second_into_silence(self):
        sounds = [(200.0, 16000, 66), (200.0, 44100, 62), (200.0, 44100, 66)] + [(seconds, sr, seed) for seed in range(4)
                                                                                for seconds, sr in ((120.0, 16000), (300.0, 44100))]
        ends = 0
        for seconds, sr, seed in sounds:
            x = bursts(seconds, sr, seed=seed)
            pieces, weights = sound_weights(x, sr)
            why = (seconds, sr, seed)
            self.assertLess(float((weights - 1.0).abs().max()), 1e-6, why)              # no fade on sound, and nothing twice
            edge, loud = int(round(V.PIECE_EDGE_S * sr)), x.abs() > V.NOTHING
            for k, (a, b) in enumerate(pieces):
                self.assertLessEqual(b - a, 28 * sr, why)                                # with a second handed along at each end: 30 s
                if a > 0 and (k == 0 or pieces[k - 1][1] != a):
                    self.assertFalse(bool(loud[a:a + edge].any()), (why, a / sr))
                    ends += 1
                if b < len(x) and (k + 1 == len(pieces) or pieces[k + 1][0] != b):
                    self.assertFalse(bool(loud[b - edge:b].any()), (why, b / sr))
                    ends += 1
            del x, weights
        self.assertGreater(ends, 60)                                                     # and there were such ends to look at


class ReportGapsTest(WithApplio):
    node = ConvertNodeTest.node

    def test_a_long_sound_that_is_one_piece_says_how_much_of_it_was_not_given_to_applio(self):
        LongRunTest.small(self)
        x = join(quiet(3.0), hiss(1.0), quiet(4.0))                                      # 8 s, more than one run may hold; all its sound is one piece
        self.assertEqual(V.plan_pieces(x, SR), [(at(2.9), at(4.1))])
        _, report = self.node(x)
        self.assertEqual(len(self.applio.runs()), 1)
        self.assertRegex(report.splitlines()[-2], r"^Converted 8\.0 s of sound; it took \d+\.\d s\.$")
        self.assertEqual(report.splitlines()[-1], "6.8 s of silence were not given to Applio and are silent in the result.")

    def test_a_cut_in_a_short_silence_is_listed_under_words_that_are_true_of_it(self):
        LongRunTest.small(self)
        x = tone_with_clicks(6.0)
        x[at(2.30):at(2.45)] = 0.0                                                       # 0.15 s of silence where the first piece must end
        pieces = V.plan_pieces(x, SR)
        self.assertEqual((pieces[0][1], pieces[1][0]), (at(2.375), at(2.375)))           # the two pieces meet in the middle of it
        _, report = self.node(x)
        self.assertIn("Cut where there was no silence of more than 0.2 s: at 00:02.4", report)
        self.assertNotIn("Cut where there was no silence:", report)
        self.assertEqual(2 * V.PIECE_EDGE_S, 0.2)


class LastWordsTest(unittest.TestCase):
    def flat(self, key):
        return " ".join((DOCS / f"{key}.md").read_text(encoding="utf-8").split())        # the docs' lines are wrapped

    def test_the_pick_doc_says_what_the_proposal_cannot_do_and_that_the_value_is_whole(self):
        pick_doc = self.flat("BFSVoicePick")
        for words in ("Two voices less than 8 semitones apart (four lines of the pitch chart) are too close for the proposal. It can still name two groups, "
                      "with a value that lies inside one of the two voices: one group is then much shorter than that person speaks. When a group holds less "
                      "than a tenth of the speech the report says so and points at the chart. Two voices show there as two heaps with little or nothing in "
                      "the lines between them; set the value in those lines yourself, and listen to `voice` and `rest`.",
                      "The value proposed is a whole number of Hz, so it can be typed into `pitch_low_hz` or `pitch_high_hz` as it stands."):
            self.assertIn(words, pick_doc)
        self.assertEqual((V.GROUP_GAP_SEMITONES, V.GROUP_GAP_SEMITONES / V.BAND_SEMITONES, V.GROUP_SMALL), (8.0, 4.0, 10))     # the figures of those words

    def test_the_convert_doc_says_what_the_node_cannot_see_and_when_the_index_is_not_needed(self):
        convert = self.flat("BFSVoiceConvert")
        tooltip = V.BFSVoiceConvert.INPUT_TYPES()["required"]["index_rate"][1]["tooltip"]
        self.assertTrue(tooltip.endswith(" 0: not used, and the index file need not be there."), tooltip)
        self.assertIn(f"| `index_rate` | 0.5 | {tooltip} |", convert)                    # the row says what the tooltip says
        self.assertIn("The node was written against Applio at commit `804d930`. If a later Applio changes its options, the run stops with Applio's own message. "
                      "What the node cannot see is an Applio that cuts shorter sound by itself. That version cuts only sound above 32 s, which is why the node "
                      "hands it 30 s at most; with an Applio that cuts earlier, speech inside a piece can come back a hundredth of a second early for every cut "
                      "Applio makes there, and no message says so.", convert)
        self.assertEqual(V.PIECE_MAX_S, 30.0)
        found = [float(v) for v in re.findall(r"without a silence of more than (\d+(?:\.\d+)?) s", convert)]
        self.assertEqual(found, [2 * V.PIECE_EDGE_S])


if __name__ == "__main__":
    unittest.main()
