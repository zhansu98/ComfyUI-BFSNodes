from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import math
import re
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name="bfs_voice_tone"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bfs_voice_tone.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load_module()
SR = 48000


def tone(freq, sr=SR, seconds=1.0, level=0.25):
    t = torch.arange(int(round(seconds * sr)), dtype=torch.float64) / sr
    return (level * torch.sin(2 * math.pi * freq * t)).float()


def rms(x):
    return float(x.double().pow(2).mean().sqrt())


def gain_db(freq, sr=SR, **settings):
    """What the tone control does to a steady tone, measured away from its ends."""
    x = tone(freq, sr)
    y = T.shape_tone(x, sr, **settings)
    edge = sr // 10
    return 20 * math.log10(rms(y[edge:-edge]) / rms(x[edge:-edge]))


OFF = {"highs_cut_db": 0.0, "body_boost_db": 0.0}


class HighsCutTest(unittest.TestCase):
    def test_the_low_and_middle_of_the_voice_are_left_alone(self):
        for freq in (100, 300, 1000, 2000):
            self.assertAlmostEqual(gain_db(freq, highs_cut_db=5.0, highs_from_hz=7500.0), 0.0, delta=0.25, msg=freq)
        self.assertAlmostEqual(gain_db(300, highs_cut_db=5.0, highs_from_hz=7500.0), 0.0, delta=0.02)

    def test_half_the_cut_is_reached_at_the_frequency_given(self):
        for cut, at in ((5.0, 7500.0), (12.0, 7500.0), (5.0, 4000.0), (3.0, 10000.0)):
            self.assertAlmostEqual(gain_db(at, highs_cut_db=cut, highs_from_hz=at), -cut / 2, delta=0.03, msg=(cut, at))

    def test_the_full_cut_is_reached_well_above_it(self):
        self.assertAlmostEqual(gain_db(40000, sr=96000, highs_cut_db=5.0, highs_from_hz=7500.0), -5.0, delta=0.15)
        self.assertAlmostEqual(gain_db(40000, sr=96000, highs_cut_db=12.0, highs_from_hz=7500.0), -12.0, delta=0.4)
        at_16k = gain_db(16000, highs_cut_db=5.0, highs_from_hz=7500.0)         # the top of a 48 kHz file
        self.assertTrue(-5.0 < at_16k < -4.0, at_16k)

    def test_the_cut_only_grows_with_frequency_and_never_boosts(self):
        freqs = (500, 2000, 4000, 6000, 7500, 9000, 12000, 16000, 20000, 23000)
        for cut in (5.0, 24.0):
            gains = [gain_db(f, highs_cut_db=cut, highs_from_hz=7500.0) for f in freqs]
            for lower, higher in zip(gains, gains[1:]):
                self.assertLessEqual(higher, lower + 1e-3, (cut, gains))
            self.assertLessEqual(max(gains), 1e-3, gains)
            self.assertGreaterEqual(min(gains), -cut - 1e-3, gains)

    def test_the_curve_is_the_analog_shelf(self):
        # values from scipy.signal.freqs of A(A s^2 + s sqrt(A)/Q + 1) / (s^2 + s sqrt(A)/Q + A), Q = 1/sqrt(2)
        known = {(5.0, 2000): -0.0265, (5.0, 4000): -0.3906, (5.0, 6000): -1.4762, (5.0, 10000): -3.7725, (5.0, 12000): -4.3149,
                 (5.0, 16000): -4.7586, (12.0, 3000): -0.3936, (12.0, 5000): -2.3094, (12.0, 6000): -3.7753, (12.0, 12000): -10.1019,
                 (24.0, 3000): -1.472, (24.0, 6000): -8.635, (24.0, 12000): -18.7034, (24.0, 20000): -22.8214}
        for (cut, freq), expected in known.items():
            curve = T.tone_curve(torch.tensor([float(freq)]), highs_cut_db=cut, highs_from_hz=7500.0, body_boost_db=0.0, body_hz=200.0)
            self.assertAlmostEqual(20 * math.log10(float(curve[0])), expected, delta=0.001, msg=(cut, freq))
            self.assertAlmostEqual(gain_db(freq, highs_cut_db=cut, highs_from_hz=7500.0), expected, delta=0.01, msg=(cut, freq))

    def test_a_small_cut_is_a_small_cut(self):
        for cut in (0.5, 1.0):
            self.assertAlmostEqual(gain_db(7500, highs_cut_db=cut, highs_from_hz=7500.0), -cut / 2, delta=0.01, msg=cut)
            self.assertAlmostEqual(gain_db(40000, sr=96000, highs_cut_db=cut, highs_from_hz=7500.0), -cut, delta=0.05, msg=cut)

    def test_a_larger_cut_cuts_more(self):
        mild, strong = (gain_db(12000, highs_cut_db=c, highs_from_hz=7500.0) for c in (3.0, 9.0))
        self.assertLess(strong, mild - 3.0)


class BodyBoostTest(unittest.TestCase):
    def test_the_boost_is_reached_at_the_frequency_given(self):
        for boost, at in ((2.0, 200.0), (6.0, 200.0), (2.0, 120.0), (12.0, 400.0)):
            self.assertAlmostEqual(gain_db(at, highs_cut_db=0.0, body_boost_db=boost, body_hz=at), boost, delta=0.03, msg=(boost, at))

    def test_the_boost_stays_around_its_frequency(self):
        settings = dict(highs_cut_db=0.0, body_boost_db=4.0, body_hz=200.0)
        self.assertAlmostEqual(gain_db(3000, **settings), 0.0, delta=0.1)
        self.assertAlmostEqual(gain_db(8000, **settings), 0.0, delta=0.02)
        self.assertAlmostEqual(gain_db(20, **settings), 0.0, delta=0.3)
        near = [gain_db(f, **settings) for f in (100, 150, 200, 300, 400)]
        self.assertEqual(max(near), near[2], near)                              # highest at 200, falling to both sides
        self.assertTrue(0.5 < near[0] < near[1] < near[2] > near[3] > near[4] > 0.5, near)

    def test_the_curve_is_the_analog_bell(self):
        # values from scipy.signal.freqs of (s^2 + s A/Q + 1) / (s^2 + s/(A Q) + 1), Q = 0.9
        known = {(2.0, 50): 0.1625, (2.0, 100): 0.7098, (2.0, 150): 1.5662, (2.0, 300): 1.2789, (2.0, 400): 0.7098, (2.0, 800): 0.1625,
                 (6.0, 100): 2.1563, (6.0, 400): 2.1563}
        for (boost, freq), expected in known.items():
            curve = T.tone_curve(torch.tensor([float(freq)]), highs_cut_db=0.0, highs_from_hz=7500.0, body_boost_db=boost, body_hz=200.0)
            self.assertAlmostEqual(20 * math.log10(float(curve[0])), expected, delta=0.001, msg=(boost, freq))
            self.assertAlmostEqual(gain_db(freq, highs_cut_db=0.0, body_boost_db=boost, body_hz=200.0), expected, delta=0.02, msg=(boost, freq))

    def test_a_small_boost_is_a_small_boost(self):
        for boost in (0.5, 1.0):
            self.assertAlmostEqual(gain_db(200, highs_cut_db=0.0, body_boost_db=boost, body_hz=200.0), boost, delta=0.01, msg=boost)

    def test_boost_and_cut_work_together_each_in_its_place(self):
        both = dict(highs_cut_db=5.0, highs_from_hz=7500.0, body_boost_db=2.0, body_hz=200.0)
        self.assertAlmostEqual(gain_db(200, **both), 2.0, delta=0.05)
        self.assertAlmostEqual(gain_db(7500, **both), -2.5, delta=0.05)
        self.assertAlmostEqual(gain_db(1500, **both), 0.0, delta=0.25)


class SoundTest(unittest.TestCase):
    def test_with_both_at_zero_the_sound_is_the_very_same(self):
        x = torch.randn(2, 2, 5000) * 0.1
        y = T.shape_tone(x, SR, **OFF)
        self.assertIs(y, x)

    def test_length_shape_and_kind_of_number_stay(self):
        for shape in ((4801,), (2, 4801), (3, 2, 4801), (1, 1, 7)):
            x = torch.randn(*shape) * 0.05
            y = T.shape_tone(x, SR, highs_cut_db=5.0, body_boost_db=2.0)
            self.assertEqual((tuple(y.shape), y.dtype), (shape, torch.float32), shape)
            self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(T.shape_tone(torch.randn(100, dtype=torch.float64) * 0.05, SR).dtype, torch.float64)

    def test_the_input_is_not_changed(self):
        x = tone(9000) + tone(200)
        before = x.clone()
        y = T.shape_tone(x, SR, highs_cut_db=6.0, body_boost_db=3.0)
        self.assertTrue(torch.equal(x, before))
        self.assertFalse(torch.equal(y, x))

    def test_each_channel_and_each_item_is_shaped_by_itself(self):
        low, high = tone(300), tone(12000)
        batch = torch.stack([torch.stack([low, high]), torch.stack([high, low])])        # [2, 2, T]
        out = T.shape_tone(batch, SR, highs_cut_db=6.0, highs_from_hz=7500.0)
        edge = SR // 10
        cut = 20 * math.log10(rms(T.shape_tone(high, SR, highs_cut_db=6.0, highs_from_hz=7500.0)[edge:-edge]) / rms(high[edge:-edge]))
        self.assertLess(cut, -4.0)
        for item, channel, source, expected in ((0, 0, low, 0.0), (0, 1, high, cut), (1, 0, high, cut), (1, 1, low, 0.0)):
            got = 20 * math.log10(rms(out[item, channel, edge:-edge]) / rms(source[edge:-edge]))
            self.assertAlmostEqual(got, expected, delta=0.02, msg=(item, channel))

    def test_silence_stays_silence_and_nothing_is_too_short(self):
        self.assertEqual(float(T.shape_tone(torch.zeros(1, 2, 4800), SR).abs().max()), 0.0)
        for n in (0, 1, 2, 3):
            x = torch.full((1, 1, n), 0.1)
            self.assertEqual(tuple(T.shape_tone(x, SR, highs_cut_db=5.0, body_boost_db=2.0).shape), (1, 1, n))
        two = T.shape_tone(torch.tensor([0.5, -0.5]), SR, highs_cut_db=12.0)             # the shortest sound that is worked on:
        self.assertAlmostEqual(float(two[0]), 0.151, delta=0.005)                        # a click of two samples comes out 10.4 dB down
        self.assertAlmostEqual(float(two[1]), -0.151, delta=0.005)

    def test_the_end_of_the_sound_does_not_come_back_at_its_start(self):
        # the work is done on the whole sound at once; without room after it the last sound would wrap round to the start
        for samples in (65536, SR):                                                      # 65536: a length that needs no rounding up
            x = torch.zeros(samples)
            x[-200:] = tone(150, seconds=200 / SR, level=0.9)                            # a loud low thump at the very end
            with contextlib.redirect_stdout(io.StringIO()):
                y = T.shape_tone(x, SR, highs_cut_db=5.0, body_boost_db=12.0, body_hz=150.0)
            self.assertLess(float(y[: samples // 2].abs().max()), 1e-5, samples)
            self.assertGreater(float(y[-400:].abs().max()), 0.5, samples)

    def test_nothing_is_shifted_turned_over_or_faded(self):
        ramp = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(2400) / 2400)
        x = tone(300)
        x[:2400] *= ramp                                                                 # faded in and out: an abrupt start has highs of its own
        x[-2400:] *= ramp.flip(0)
        y = T.shape_tone(x, SR, highs_cut_db=5.0, highs_from_hz=7500.0)                  # 300 Hz is far below the cut
        self.assertLess(float((y - x).abs().max()), 1e-4)                                # sample by sample
        # the ends: a sound that starts and stops abruptly comes out the same alone as with silence around it
        loud = (0.4 * torch.cos(2 * math.pi * 300 * torch.arange(6000) / SR)).float()
        both = dict(highs_cut_db=5.0, highs_from_hz=7500.0, body_boost_db=3.0, body_hz=200.0)
        alone = T.shape_tone(loud, SR, **both)
        inside = T.shape_tone(torch.cat([torch.zeros(20000), loud, torch.zeros(20000)]), SR, **both)[20000:26000]
        self.assertLess(float((alone - inside).abs().max()), 1e-5)
        self.assertGreater(float(alone[-64:].abs().max()), 0.2)                          # and its last samples are still there
        click = torch.zeros(4001)
        click[2000] = 0.5
        y = T.shape_tone(click, SR, highs_cut_db=5.0, highs_from_hz=7500.0, body_boost_db=3.0)
        self.assertEqual(int(y.abs().argmax()), 2000)                                    # a click stays where it is
        self.assertGreater(float(y[2000]), 0.2)                                          # and the right way up
        self.assertTrue(torch.allclose(y[2001:2400], y[1601:2000].flip(0), atol=1e-6))   # the same before it as after it

    def test_there_is_room_enough_after_the_sound_for_the_longest_ring(self):
        # a length `short` under a power of two: with less room than `short` the sound would be worked on in that
        # power of two, and the low ring of its loud end would come back at its start (with 0.15 s of room: 9e-9; beyond that it cannot be told from nothing)
        for sr, power in ((SR, 65536), (96000, 131072)):
            for seconds in (0.02, 0.06, 0.12, 0.15):
                samples = power - int(seconds * sr)
                x = torch.zeros(samples, dtype=torch.float64)
                x[-sr // 240:] = tone(60, sr=sr, seconds=1 / 240, level=0.9).double()
                with contextlib.redirect_stdout(io.StringIO()):
                    y = T.shape_tone(x, sr, highs_cut_db=24.0, highs_from_hz=20000.0, body_boost_db=12.0, body_hz=60.0)
                self.assertLess(float(y[: samples // 2].abs().max()), 1e-9, (sr, seconds))

    def test_the_result_holds_no_more_memory_than_the_sound(self):
        for shape in ((1, 1, 30000), (30000,), (2, 2, 30000)):
            y = T.shape_tone(torch.randn(*shape) * 0.05, SR, highs_cut_db=5.0)
            self.assertEqual(y.untyped_storage().nbytes(), y.numel() * 4, shape)

    def test_the_sample_rate_may_be_any_kind_of_number_but_must_be_one(self):
        import numpy as np
        x = tone(9000)
        plain = T.shape_tone(x, 48000, highs_cut_db=6.0)
        for rate in (48000.0, np.int64(48000), np.float32(48000), torch.tensor(48000)):
            self.assertTrue(torch.equal(T.shape_tone(x, rate, highs_cut_db=6.0), plain), repr(rate))
        for bad in (None, float("nan"), float("inf"), "fast", [48000, 48000]):
            with self.assertRaises(ValueError, msg=repr(bad)) as cm:
                T.shape_tone(x, bad, highs_cut_db=6.0)
            self.assertIn("BFS Voice Tone: the audio has no usable sample rate", str(cm.exception))

    def test_any_sample_rate_works_and_the_cut_is_placed_in_hertz(self):
        for sr in (16000, 22050, 44100, 48000, 96000):
            self.assertAlmostEqual(gain_db(4000, sr=sr, highs_cut_db=6.0, highs_from_hz=4000.0), -3.0, delta=0.03, msg=sr)
            self.assertAlmostEqual(gain_db(200, sr=sr, highs_cut_db=0.0, body_boost_db=3.0, body_hz=200.0), 3.0, delta=0.03, msg=sr)

    def test_a_cut_from_above_the_top_of_the_file_changes_next_to_nothing(self):
        self.assertAlmostEqual(gain_db(3000, sr=16000, highs_cut_db=5.0, highs_from_hz=20000.0), 0.0, delta=0.1)


class FullScaleTest(unittest.TestCase):
    def test_a_boost_that_would_go_above_full_scale_turns_the_whole_sound_down(self):
        x = tone(200, level=0.9) + tone(2000, level=0.05)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            y = T.shape_tone(x, SR, highs_cut_db=0.0, body_boost_db=6.0, body_hz=200.0)
        self.assertLessEqual(float(y.abs().max()), 1.0)
        self.assertGreater(float(y.abs().max()), 0.98)                                   # only as far as needed
        spec_in, spec_out = torch.fft.rfft(x.double()).abs(), torch.fft.rfft(y.double()).abs()
        ratio = (spec_out[200] / spec_in[200]) / (spec_out[2000] / spec_in[2000])        # the shape of the tone control is kept
        self.assertAlmostEqual(20 * math.log10(float(ratio)), 6.0, delta=0.1)
        self.assertIn("[BFSNodes] Voice Tone: turned down by", out.getvalue())
        said = [float(n) for n in re.findall(r"turned down by ([0-9.]+) dB", out.getvalue())]
        self.assertEqual(len(said), 1)
        self.assertAlmostEqual(said[0], 20 * math.log10(0.9 * 10 ** (6 / 20)), delta=0.3)   # 0.9 lifted by 6 dB is 5.1 dB too much
        self.assertIn("dB so that no sample is above full scale", out.getvalue())

    def test_a_sound_that_stays_below_full_scale_is_not_turned_down(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertAlmostEqual(gain_db(300, highs_cut_db=5.0, body_boost_db=0.0), 0.0, delta=0.02)
            self.assertAlmostEqual(gain_db(200, highs_cut_db=5.0, body_boost_db=2.0), 2.0, delta=0.03)
        self.assertEqual(out.getvalue(), "")

    def test_a_sound_just_below_full_scale_is_not_turned_down(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            y = T.shape_tone(tone(300, level=0.9995), SR, highs_cut_db=5.0)
        self.assertEqual(out.getvalue(), "")
        self.assertGreater(float(y.abs().max()), 0.9993)

    def test_each_item_of_a_batch_is_turned_down_by_itself(self):
        loud, quiet = tone(200, level=0.9), tone(200, level=0.1)
        with contextlib.redirect_stdout(io.StringIO()):
            y = T.shape_tone(torch.stack([loud, quiet])[:, None], SR, highs_cut_db=0.0, body_boost_db=6.0, body_hz=200.0)
        edge = SR // 10
        self.assertLessEqual(float(y[0].abs().max()), 1.0)
        self.assertAlmostEqual(20 * math.log10(rms(y[1, 0, edge:-edge]) / rms(quiet[edge:-edge])), 6.0, delta=0.03)

    def test_the_two_channels_of_one_item_are_turned_down_together(self):
        left, right = tone(200, level=0.9), tone(200, level=0.3)
        with contextlib.redirect_stdout(io.StringIO()):
            y = T.shape_tone(torch.stack([left, right])[None], SR, highs_cut_db=0.0, body_boost_db=6.0, body_hz=200.0)
        edge = SR // 10
        self.assertAlmostEqual(rms(y[0, 0, edge:-edge]) / rms(y[0, 1, edge:-edge]), 3.0, delta=0.01)   # the balance stays
        self.assertLessEqual(float(y.abs().max()), 1.0)
        self.assertGreater(float(y.abs().max()), 0.98)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            flat = T.shape_tone(torch.stack([left, right]), SR, highs_cut_db=0.0, body_boost_db=6.0, body_hz=200.0)   # [channels, samples]
        self.assertTrue(torch.allclose(flat, y[0], atol=1e-6))
        self.assertEqual(out.getvalue().count("turned down by"), 1)                      # once for the sound, not once per channel
        with contextlib.redirect_stdout(io.StringIO()):
            swapped = T.shape_tone(torch.stack([right, left])[None], SR, highs_cut_db=0.0, body_boost_db=6.0, body_hz=200.0)
        self.assertTrue(torch.allclose(swapped[0, 1], y[0, 0], atol=1e-6))               # whichever channel is the loud one
        self.assertLessEqual(float(swapped.abs().max()), 1.0)


class SettingsTest(unittest.TestCase):
    def test_a_value_outside_its_range_stops_with_its_name(self):
        # a linked value is not checked by ComfyUI against the widget's range
        x = tone(300)
        for name, bad in (("highs_cut_db", -1.0), ("highs_cut_db", 24.5), ("highs_from_hz", 999.0), ("highs_from_hz", 20001.0),
                          ("body_boost_db", -0.5), ("body_boost_db", 12.5), ("body_hz", 59.0), ("body_hz", 1001.0),
                          ("highs_cut_db", float("nan")), ("body_hz", float("inf"))):
            with self.assertRaises(ValueError, msg=(name, bad)) as cm:
                T.shape_tone(x, SR, **{name: bad})
            self.assertIn(f"BFS Voice Tone: {name}", str(cm.exception))
            self.assertIn("must be between", str(cm.exception))
        for name, (low, high) in T.LIMITS.items():
            for edge in (low, high):
                T.shape_tone(x, SR, **{name: edge})                                      # the limits themselves are allowed

    def test_a_sample_rate_that_is_no_rate_stops(self):
        for bad in (0, -48000):
            with self.assertRaises(ValueError) as cm:
                T.shape_tone(tone(300), bad)
            self.assertIn("BFS Voice Tone: the audio has no usable sample rate", str(cm.exception))


class NodeTest(unittest.TestCase):
    def test_the_node_as_comfyui_sees_it(self):
        types = T.BFSVoiceTone.INPUT_TYPES()
        self.assertEqual(list(types), ["required"])
        self.assertEqual(list(types["required"]), ["audio", "highs_cut_db", "highs_from_hz", "body_boost_db", "body_hz"])
        self.assertEqual(types["required"]["audio"][0], "AUDIO")
        expected = {"highs_cut_db": (5.0, 0.0, 24.0, 0.5), "highs_from_hz": (7500.0, 1000.0, 20000.0, 100.0),
                    "body_boost_db": (0.0, 0.0, 12.0, 0.5), "body_hz": (200.0, 60.0, 1000.0, 10.0)}
        for name, (default, low, high, step) in expected.items():
            kind, opts = types["required"][name]
            self.assertEqual((kind, opts["default"], opts["min"], opts["max"], opts["step"]), ("FLOAT", default, low, high, step), name)
            self.assertEqual(T.LIMITS[name], (low, high), name)
            self.assertTrue(opts["tooltip"].strip(), name)
        self.assertEqual((T.BFSVoiceTone.RETURN_TYPES, T.BFSVoiceTone.RETURN_NAMES), (("AUDIO",), ("audio",)))
        self.assertEqual((T.BFSVoiceTone.FUNCTION, T.BFSVoiceTone.CATEGORY), ("shape", "BFS/voice"))
        self.assertTrue(T.BFSVoiceTone.DESCRIPTION.strip())
        self.assertFalse(hasattr(T.BFSVoiceTone, "VALIDATE_INPUTS"))                     # so ComfyUI keeps checking the ranges itself
        self.assertEqual(inspect.getfullargspec(T.BFSVoiceTone.shape).args,
                         ["self", "audio", "highs_cut_db", "highs_from_hz", "body_boost_db", "body_hz"])
        self.assertEqual(T.NODE_CLASS_MAPPINGS, {"BFSVoiceTone": T.BFSVoiceTone})
        self.assertEqual(T.NODE_DISPLAY_NAME_MAPPINGS, {"BFSVoiceTone": "BFS Voice Tone"})

    def test_the_node_gives_back_audio_at_the_same_rate_and_keeps_the_input(self):
        wave = (tone(300, sr=44100) + tone(12000, sr=44100))[None, None]
        audio = {"waveform": wave, "sample_rate": 44100, "extra": "kept"}
        before = wave.clone()
        (out,) = T.BFSVoiceTone().shape(audio, 5.0, 7500.0, 0.0, 200.0)
        self.assertEqual((out["sample_rate"], out["extra"], tuple(out["waveform"].shape)), (44100, "kept", tuple(wave.shape)))
        self.assertIsNot(out, audio)
        self.assertTrue(torch.equal(audio["waveform"], before))
        spec_in, spec_out = torch.fft.rfft(wave[0, 0].double()).abs(), torch.fft.rfft(out["waveform"][0, 0].double()).abs()
        self.assertAlmostEqual(20 * math.log10(float(spec_out[300] / spec_in[300])), 0.0, delta=0.05)
        self.assertLess(20 * math.log10(float(spec_out[12000] / spec_in[12000])), -3.5)

    def test_with_both_at_zero_the_node_hands_the_audio_on_untouched(self):
        audio = {"waveform": torch.randn(1, 2, 1000) * 0.1, "sample_rate": 48000}
        (out,) = T.BFSVoiceTone().shape(audio, 0.0, 7500.0, 0.0, 200.0)
        self.assertIs(out["waveform"], audio["waveform"])

    def test_registered_in_the_pack_with_a_guard(self):
        text = (ROOT / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .bfs_voice_tone import NODE_CLASS_MAPPINGS as TONE_NODE_CLASS_MAPPINGS", text)
        self.assertIn("from .bfs_voice_tone import NODE_DISPLAY_NAME_MAPPINGS as TONE_NODE_DISPLAY_NAME_MAPPINGS", text)
        self.assertIn('print(f"[BFSNodes] Voice tone node not loaded: {_e!r}")', text)
        self.assertIn("TONE_NODE_CLASS_MAPPINGS, TONE_NODE_DISPLAY_NAME_MAPPINGS = {}, {}", text)
        self.assertEqual(text.count("**TONE_NODE_CLASS_MAPPINGS,"), 1)
        self.assertEqual(text.count("**TONE_NODE_DISPLAY_NAME_MAPPINGS,"), 1)
        before = text[:text.index("from .bfs_voice_tone import")]
        self.assertTrue(before.rstrip().endswith("try:"))
        self.assertIn('version = "1.131.0"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_the_module_needs_nothing_but_torch(self):
        source = (ROOT / "bfs_voice_tone.py").read_text(encoding="utf-8")
        imports = sorted(line.strip() for line in source.splitlines() if line.startswith(("import ", "from ")))
        self.assertEqual(imports, ["from __future__ import annotations", "import math", "import torch"])


class DocsTest(unittest.TestCase):
    def test_docs_say_what_matters(self):
        doc = (ROOT / "web" / "js" / "docs" / "BFSVoiceTone.md").read_text(encoding="utf-8")
        for text in ("# BFS Voice Tone", "VoxCPM TTS", "`highs_cut_db`", "`highs_from_hz`", "`body_boost_db`", "`body_hz`",
                     "half of the cut", "0: off", "above 8 kHz", "cannot put back", "turned down", "length and the sample rate stay",
                     "not for training clips", "fades in gently from about half this frequency", "| dB | 0.0 | -0.4 | -1.5 | -2.5 | -3.8 | -4.3 | -4.8 |",
                     "In the voice this node was made for", "already arrives above", "10 to 20 times the memory", "With a large cut it starts lower"):
            self.assertIn(text, doc, text)
        tips = {name: opts[1]["tooltip"] for name, opts in T.BFSVoiceTone.INPUT_TYPES()["required"].items()}
        for stale in ("stays as it is", "Training does not change it", "deep voice"):   # none of these was ever shown
            for where in (doc, (ROOT / "README.md").read_text(encoding="utf-8"), *tips.values()):
                self.assertNotIn(stale, where, stale)
        self.assertIn("0.4 dB at 4000 Hz, 1.5 dB at 6000 Hz", tips["highs_from_hz"])
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for text in ("### BFS Voice Tone (1.131.0)", "highs_cut_db", "body_boost_db", "web/js/docs/BFSVoiceTone.md"):
            self.assertIn(text, readme, text)


if __name__ == "__main__":
    unittest.main()
