"""BFS Voice Tone: a gentle tone control for generated speech.

VoxCPM2 hears sound only up to 8 kHz and makes up everything above that for its 48 kHz output; that made-up top can
sound tinny. This node turns the highs down (a high shelf) and can lift the body of the voice (a wide bell around
200 Hz). The whole sound is worked on at once, in the frequency domain, with the curves of the usual analog shelf and
bell filters: nothing is shifted in time, the length and the sample rate stay.

Nothing here imports ComfyUI or another node pack.
"""
from __future__ import annotations

import math

import torch

LIMITS = {"highs_cut_db": (0.0, 24.0), "highs_from_hz": (1000.0, 20000.0), "body_boost_db": (0.0, 12.0), "body_hz": (60.0, 1000.0)}
SHELF_Q = 1.0 / math.sqrt(2.0)      # the steepest shelf that has no bump before it falls
BODY_Q = 0.9                        # about an octave and a half wide
ROOM_S = 0.25                       # empty room after the sound while it is worked on, so its end cannot wrap to its start
FULL_SCALE = 1.0


def tone_curve(freqs: torch.Tensor, *, highs_cut_db: float, highs_from_hz: float, body_boost_db: float, body_hz: float) -> torch.Tensor:
    """How much each frequency (Hz) is turned up or down, as a factor. 1 everywhere when both amounts are 0.

    The highs: the analog high shelf  A (A s^2 + s sqrt(A)/Q + 1) / (s^2 + s sqrt(A)/Q + A),  s = j f / highs_from_hz,
    A = 10^(-cut/40): untouched far below, half the cut (in dB) at highs_from_hz, the full cut far above.
    The body: the analog bell  (s^2 + s A/Q + 1) / (s^2 + s/(A Q) + 1),  s = j f / body_hz,  A = 10^(boost/40):
    the full boost at body_hz, untouched far from it."""
    f = freqs.to(torch.float64)
    gain = torch.ones_like(f)
    if highs_cut_db > 0:
        a = 10.0 ** (-highs_cut_db / 40.0)
        w = f / highs_from_hz
        k = math.sqrt(a) / SHELF_Q
        gain = gain * a * torch.hypot(1.0 - a * w * w, k * w) / torch.hypot(a - w * w, k * w)
    if body_boost_db > 0:
        a = 10.0 ** (body_boost_db / 40.0)
        w = f / body_hz
        gain = gain * torch.hypot(1.0 - w * w, (a / BODY_Q) * w) / torch.hypot(1.0 - w * w, w / (a * BODY_Q))
    return gain


def shape_tone(wave: torch.Tensor, rate, *, highs_cut_db: float = 5.0, highs_from_hz: float = 7500.0,
               body_boost_db: float = 0.0, body_hz: float = 200.0) -> torch.Tensor:
    """wave [..., samples] (one sound, [channels, samples] or [items, channels, samples]) with its tone shaped.

    With both amounts at 0 the very same tensor comes back. The input is never changed. If the result of an item
    would go above full scale, that whole item (all its channels alike) is turned down just far enough, and the
    console says by how much."""
    settings = {"highs_cut_db": highs_cut_db, "highs_from_hz": highs_from_hz, "body_boost_db": body_boost_db, "body_hz": body_hz}
    for name, value in settings.items():
        low, high = LIMITS[name]
        if not isinstance(value, (int, float)) or not low <= value <= high:      # NaN fails the comparison too
            raise ValueError(f"BFS Voice Tone: {name} ({value}) must be between {low:g} and {high:g}.")
    try:
        rate = float(rate)                                                  # some nodes hand on a numpy or tensor number
    except (TypeError, ValueError):
        rate = 0.0
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"BFS Voice Tone: the audio has no usable sample rate ({rate:g}).")
    samples = wave.shape[-1]
    if (highs_cut_db == 0 and body_boost_db == 0) or samples < 2:
        return wave
    x = wave if wave.dtype in (torch.float32, torch.float64) else wave.float()
    size = 1 << (samples + int(round(ROOM_S * rate)) - 1).bit_length()      # a power of two: fast, and at least the room asked for
    spectrum = torch.fft.rfft(x, n=size, dim=-1)
    gain = tone_curve(torch.fft.rfftfreq(size, d=1.0 / rate), **settings).to(device=x.device, dtype=x.dtype)    # worked out on the CPU
    out = torch.fft.irfft(spectrum * gain, n=size, dim=-1)[..., :samples]
    out = out.reshape(wave.shape).clone()       # its own memory: the room is let go, and `items` below is a view of it
    items = out.reshape(out.shape[0], -1) if out.dim() >= 3 else out.reshape(1, -1)      # [samples] and [channels, samples]: one item
    for i in range(items.shape[0]):                                         # one item: all its channels together
        peak = float(items[i].abs().max())
        if peak > FULL_SCALE:
            items[i] *= FULL_SCALE / peak
            print(f"[BFSNodes] Voice Tone: turned down by {20.0 * math.log10(peak / FULL_SCALE):.1f} dB so that no sample is above full scale")
    return out


class BFSVoiceTone:
    """Turns the highs of a voice down and, if wanted, its body up."""

    @classmethod
    def INPUT_TYPES(cls):
        (cut_low, cut_high), (from_low, from_high) = LIMITS["highs_cut_db"], LIMITS["highs_from_hz"]
        (boost_low, boost_high), (body_low, body_high) = LIMITS["body_boost_db"], LIMITS["body_hz"]
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "The speech to shape, for example the output of VoxCPM TTS."}),
            "highs_cut_db": ("FLOAT", {"default": 5.0, "min": cut_low, "max": cut_high, "step": 0.5, "tooltip": "How far the highs are turned down, in dB. 0: off. 5 takes the tinny edge off VoxCPM2's speech; more sounds duller."}),
            "highs_from_hz": ("FLOAT", {"default": 7500.0, "min": from_low, "max": from_high, "step": 100.0, "tooltip": "The middle of the cut: at this frequency half of it is reached, well above it the whole cut, and it fades in gently from about half this frequency (with the defaults: 0.4 dB at 4000 Hz, 1.5 dB at 6000 Hz). Lower: more of the voice is dulled."}),
            "body_boost_db": ("FLOAT", {"default": 0.0, "min": boost_low, "max": boost_high, "step": 0.5, "tooltip": "How far the body of the voice is lifted, in dB. 0: off. Try 2 for a thin voice; much more sounds boomy."}),
            "body_hz": ("FLOAT", {"default": 200.0, "min": body_low, "max": body_high, "step": 10.0, "tooltip": "Where the body is lifted: the full boost at this frequency, less to both sides (about a third of it one octave away). Set it by ear. Not used while body_boost_db is 0."}),
        }}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    OUTPUT_TOOLTIPS = ("The same speech with its tone shaped: same length, same sample rate.",)
    FUNCTION = "shape"
    CATEGORY = "BFS/voice"
    DESCRIPTION = "A gentle tone control for generated speech: turns the highs down (takes the tinny edge off VoxCPM2's output) and can lift the body of the voice. Put it after VoxCPM TTS."

    def shape(self, audio, highs_cut_db, highs_from_hz, body_boost_db, body_hz):
        wave = shape_tone(audio["waveform"], audio["sample_rate"], highs_cut_db=float(highs_cut_db), highs_from_hz=float(highs_from_hz),
                          body_boost_db=float(body_boost_db), body_hz=float(body_hz))
        return ({**audio, "waveform": wave},)


NODE_CLASS_MAPPINGS = {"BFSVoiceTone": BFSVoiceTone}
NODE_DISPLAY_NAME_MAPPINGS = {"BFSVoiceTone": "BFS Voice Tone"}
