"""BFS Voice Pick, BFS Voice Convert, BFS Voice Join, BFS Voice Video: replacing one voice in a recording by another (voice conversion).

BFS Voice Pick finds the stretches of one voice by its pitch and hands them on as a sound of their own, with
everything else as a second sound of the same length; the two add up to the input again.

BFS Voice Convert gives that speech another voice. The voice is one trained in Applio (RVC), and Applio is run as a
program of its own, in its own folder and Python: nothing of it is imported, copied or installed here.

BFS Voice Join puts the converted speech back where the old voice was, at its level, over everything that was
left and the background.

BFS Voice Video writes a copy of a video with the finished sound. The picture is copied as it is, by the ffmpeg
program of the server: nothing of ffmpeg is imported or copied here either.

Nothing here imports ComfyUI or another node pack at the top.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave as wave_file

import numpy as np
import torch

STEP_S = 0.01                   # everything is worked out in steps of 10 ms

# ---- pitch
PITCH_RATE = 16000              # the pitch is read at this rate
PITCH_FRAME = 1024              # samples looked at for one step (64 ms)
PITCH_HOP = 160                 # one step
PITCH_LEAD = 410                # samples of the frame before its step: the part compared sits around the step
PITCH_MIN_HZ = 60.0
PITCH_MAX_HZ = 1000.0
PITCH_DIP = 0.15                # the first dip of the difference below this is the period
PITCH_NEAR = 0.05               # ... or the first dip this close to the deepest one (else a high voice in noise reads an octave low)
PITCH_NONE = 0.30               # a frame whose dip is above this has no pitch
PITCH_QUIET = 1e-9              # mean power below this: nothing there
PITCH_BLOCK = 1024              # frames worked on at once

# ---- level (as in BFS Voice Dataset)
LEVEL_FRAME_S = 0.020
TOP_QUANTILE = 0.999            # the loudest moments (a few stray peaks left out)
VOICE_RANGE_DB = 30.0           # frames within this of the loudest are the voice
REF_QUANTILE = 0.95             # the "voice level": this share of the voice frames is at or below it
MIN_VOICE_DB = -50.0            # loudest moments below this: no usable voice
ABS_FLOOR_DB = -60.0            # the pause threshold never goes below this

# ---- picking
RUN_GAP_S = 0.15                # a gap without pitch shorter than this stays inside a run (consonants)
RUN_JUMP_SEMITONES = 5.0        # the pitch jumping by more than this between two steps: another run
RUN_MIN_S = 0.08                # less pitched sound than this is no run
SLIP_S = 0.30                   # a run shorter than this between two runs of the other kind takes their kind
JOIN_S = 0.60                   # picked runs closer than this, with nothing left between them, are one stretch
GROW_S = 0.30                   # a stretch grows over sound without pitch (consonants, breath) by at most this
PAD_BEFORE_S = 0.05             # and then gets this much room before
PAD_AFTER_S = 0.10              # and after
FADE_S = 0.020                  # the fade at each end of a stretch
MASK_JOIN_S = 0.07              # stretches closer than this are one; below RUN_MIN_S, so that a run that is left is never joined over
NO_PITCH_S = 0.15               # sound without pitch at least this long is listed in the report
GROUP_GAP_SEMITONES = 8.0       # two groups of pitch: the runs can be parted so that the middles of the two parts are at least this far apart
GROUP_MIN_S = 1.0               # and each part holds at least this much
GROUP_TRIM = 10                 # at the inner edge of each side one part in this many of the smaller side is not counted
GROUP_SMALL = 10                # a group that holds less than one part in this many of the speech gets a word of caution in the report
BAND_SEMITONES = 2              # the pitch chart: one line per band of this width
MARK_S = 0.2                    # one mark of the chart
MARKS_MAX = 50
LISTED = 200                    # stretches listed in the report

PICK_LIMITS = {"pitch_low_hz": (60.0, 1000.0), "pitch_high_hz": (60.0, 1000.0), "silence_db": (20.0, 60.0)}

KIND_IN, KIND_OUT = "picked", "left"
KIND_NONE_IN, KIND_NONE_OUT = "no pitch, taken with its neighbours", "no pitch, left"

one = lambda v: v[0] if isinstance(v, (list, tuple)) and v else v     # ComfyUI: a list, or (None,) for a linked input


def stamp(seconds: float) -> str:
    tenths = int(round(max(0.0, seconds) * 10))                  # rounded first: 59.96 s is 01:00.0, never 00:60.0
    return f"{tenths // 600:02d}:{tenths % 600 / 10:04.1f}"


def usable_rate(rate, node: str) -> float:
    try:
        rate = float(rate)                                                  # some nodes hand on a numpy or tensor number
    except (TypeError, ValueError):
        rate = 0.0
    if not math.isfinite(rate) or rate < 1:
        raise ValueError(f"{node}: the audio has no usable sample rate ({rate:g}).")
    return rate


def in_range(name: str, value, limits: dict, node: str) -> str:
    """'' when the setting is inside its limits, else the message."""
    low, high = limits[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:     # NaN fails the comparison too
        return f"{node}: {name} ({value}) must be between {low:g} and {high:g}."
    return ""


def to_pitch_rate(x: torch.Tensor, rate: float) -> torch.Tensor:
    """One channel [samples] at 16 kHz."""
    if rate == PITCH_RATE or not x.numel():
        return x
    import torchaudio
    return torchaudio.functional.resample(x[None], int(round(rate)), PITCH_RATE)[0]


def step_count(samples: int, rate: float) -> int:
    return int(samples * round(1 / STEP_S) // int(round(rate))) if samples else 0


# ---------------------------------------------------------------- pitch

def track_pitch(wave: torch.Tensor, rate) -> np.ndarray:
    """The pitch in Hz of every 10 ms step of one channel [samples] (more channels are averaged); 0: no pitch there.

    The YIN method: for every step the sound around it is compared with itself moved along by every period between
    1/1000 s and 1/60 s; where the two differ least, that is the period. A sound shorter than one frame gives no step."""
    rate = usable_rate(rate, "BFS Voice Pick")
    x = wave.detach().to("cpu", torch.float32)
    x = x.flatten(0, -2).mean(0) if x.dim() > 1 else x
    steps = step_count(x.numel(), rate)
    x = to_pitch_rate(x, rate)
    if x.numel() < PITCH_FRAME or steps < 1:
        return np.zeros(0, dtype=np.float32)
    return yin(x, steps)


def yin(x: torch.Tensor, steps: int) -> np.ndarray:
    """x [samples] at 16 kHz -> Hz per step, step k sitting at sample k * PITCH_HOP."""
    shortest, longest = int(PITCH_RATE / PITCH_MAX_HZ), int(math.ceil(PITCH_RATE / PITCH_MIN_HZ))
    width = PITCH_FRAME - longest                                # samples compared at every period
    need = (steps - 1) * PITCH_HOP + PITCH_FRAME
    padded = torch.nn.functional.pad(x, (PITCH_LEAD, max(0, need - PITCH_LEAD - x.numel())))
    frames = padded.unfold(0, PITCH_FRAME, PITCH_HOP)[:steps]
    size = 1 << (PITCH_FRAME + width - 1).bit_length()
    periods = torch.arange(longest + 1)
    out = []
    for i in range(0, steps, PITCH_BLOCK):
        f = frames[i:i + PITCH_BLOCK].double()
        f = f - f.mean(dim=1, keepdim=True)
        # difference(p) = sum over the first `width` samples of (f[j] - f[j + p])^2, through the FFT
        cross = torch.fft.irfft(torch.fft.rfft(f, n=size) * torch.fft.rfft(f[:, :width], n=size).conj(), n=size)[:, :longest + 1]
        power = torch.cumsum(torch.nn.functional.pad(f * f, (1, 0)), dim=1)
        here = power[:, width:width + 1] - power[:, 0:1]
        there = power[:, periods + width] - power[:, periods]
        diff = (here + there - 2 * cross).clamp_min(0)
        diff[:, 0] = 0
        norm = torch.ones_like(diff)                             # each difference against the mean of those before it
        norm[:, 1:] = diff[:, 1:] * periods[1:] / torch.cumsum(diff[:, 1:], dim=1).clamp_min(1e-12)
        c = norm[:, shortest:longest + 1]
        left = torch.nn.functional.pad(c[:, :-1], (1, 0), value=float("inf"))
        right = torch.nn.functional.pad(c[:, 1:], (0, 1), value=float("inf"))
        dip = (c <= left) & (c < right)
        deepest = c.min(dim=1, keepdim=True).values
        wanted = dip & ((c < PITCH_DIP) | (c < deepest + PITCH_NEAR))
        first = wanted.float().argmax(dim=1)                     # the first such dip: the shortest period that fits
        depth = c.gather(1, first[:, None])[:, 0]
        at = (first + shortest).clamp(1, longest - 1)
        a, b, d = (norm.gather(1, (at + k)[:, None])[:, 0] for k in (-1, 0, 1))
        bend = a - 2 * b + d                                     # a parabola through the three points gives the exact period
        move = torch.where(bend.abs() > 1e-12, 0.5 * (a - d) / bend, torch.zeros_like(bend)).clamp(-1, 1)
        hz = PITCH_RATE / (at.double() + move)
        heard = (depth < PITCH_NONE) & (here[:, 0] / width > PITCH_QUIET) & (hz >= PITCH_MIN_HZ) & (hz <= PITCH_MAX_HZ)
        out.append(torch.where(heard, hz, torch.zeros_like(hz)))
    return torch.cat(out).float().numpy()


# ---------------------------------------------------------------- picking

def step_levels(x: torch.Tensor, steps: int) -> np.ndarray:
    """dB of the 20 ms around every step of x [samples] at 16 kHz."""
    if not steps:
        return np.zeros(0, dtype=np.float64)
    frame = int(round(LEVEL_FRAME_S * PITCH_RATE))
    need = (steps - 1) * PITCH_HOP + frame
    padded = torch.nn.functional.pad(x.float() ** 2, (frame // 2, max(0, need - frame // 2 - x.numel())))
    power = torch.nn.functional.avg_pool1d(padded[None, None], frame, PITCH_HOP)[0, 0][:steps]
    return 10.0 * np.log10(power.double().numpy() + 1e-10)


def sounding_steps(db: np.ndarray, silence_db: float) -> np.ndarray:
    """True where there is sound: louder than the voice level minus silence_db. All False when there is no voice."""
    if not len(db):
        return np.zeros(0, dtype=bool)
    top = float(np.quantile(db, TOP_QUANTILE))
    if top < MIN_VOICE_DB:
        return np.zeros(len(db), dtype=bool)
    ref = float(np.quantile(db[db > top - VOICE_RANGE_DB], REF_QUANTILE))
    return db > max(ref - float(silence_db), ABS_FLOOR_DB)


def blocks(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of every run of True, end exclusive."""
    if not len(mask):
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def find_runs(hz: np.ndarray, low: float, high: float) -> list[dict]:
    """Runs of pitch: {"start", "end" (steps, end exclusive), "hz" (the middle pitch), "steps" (with pitch), "kind",
    "outside" (share of its pitched steps outside [low, high])}.

    A gap without pitch shorter than RUN_GAP_S stays inside a run; a jump of more than RUN_JUMP_SEMITONES between two
    pitched steps starts another; less than RUN_MIN_S of pitch is no run. A run is picked when its middle pitch is
    inside [low, high]; a short one between two of the other kind takes their kind (a slip of the tracker), round after
    round until nothing changes, so a chain of short runs is settled from its ends inwards."""
    where = np.flatnonzero(hz > 0)
    spans = []
    if len(where):
        start = last = int(where[0])
        for i in where[1:]:
            i = int(i)
            gap = (i - last - 1) * STEP_S
            jump = abs(12.0 * math.log2(hz[i] / hz[last]))
            if gap >= RUN_GAP_S - 1e-9 or jump > RUN_JUMP_SEMITONES:
                spans.append((start, last + 1))
                start = i
            last = i
        spans.append((start, last + 1))
    runs = []
    for s, e in spans:
        v = hz[s:e][hz[s:e] > 0]
        if len(v) * STEP_S < RUN_MIN_S - 1e-9:
            continue
        middle = float(np.median(v))
        runs.append({"start": s, "end": e, "hz": middle, "steps": int(len(v)),
                     "kind": KIND_IN if low <= middle <= high else KIND_OUT,
                     "outside": float(np.mean((v < low) | (v > high)))})
    if len(runs) < 3:
        return runs                                              # the first and the last run stand as they are
    near = int(round(RUN_GAP_S / STEP_S))
    starts, ends = (np.array([r[key] for r in runs], dtype=np.int64) for key in ("start", "end"))
    picked = np.array([r["kind"] == KIND_IN for r in runs])
    slip = (((ends - starts)[1:-1] * STEP_S < SLIP_S - 1e-9)     # the runs that can take their neighbours' kind: short, and close to both
            & (starts[1:-1] - ends[:-2] <= near) & (starts[2:] - ends[1:-1] <= near))
    for _ in range(len(runs)):                                   # round after round until nothing changes: a chain of short runs is settled from its ends inwards
        turned = slip & (picked[:-2] == picked[2:]) & (picked[:-2] != picked[1:-1])      # within a round each run is judged by what its neighbours were
        if not turned.any():
            break
        picked[1:-1] ^= turned
    for r, is_picked in zip(runs, picked.tolist()):
        r["kind"] = KIND_IN if is_picked else KIND_OUT
    return runs


def border(db: np.ndarray, sounding: np.ndarray, a: int, b: int, towards_end: bool) -> int:
    """Where a picked stretch must stop on its way through the steps [a, b) to a run that is left: the middle of the
    first pause on the way, or with no pause the quietest step. `towards_end`: the stretch comes from a."""
    if b <= a:
        return a if towards_end else b
    pauses = [(a + s, a + e) for s, e in blocks(~sounding[a:b])]
    if pauses:
        s, e = pauses[0] if towards_end else pauses[-1]
        return (s + e) // 2
    quietest = a + int(np.argmin(db[a:b]))
    return quietest if towards_end else quietest + 1


def pick_stretches(runs: list[dict], db: np.ndarray, sounding: np.ndarray) -> list[tuple[int, int]]:
    """The picked stretches as (start, end) in steps, end exclusive: picked runs close to each other with nothing left
    between them, grown over sound without pitch and given a little room, never past the border to a run that is left;
    a border is set only where this stretch and that run could both get to."""
    steps = len(db)
    groups: list[list[int]] = []
    for k, r in enumerate(runs):
        if r["kind"] != KIND_IN:
            continue
        if groups and groups[-1][-1] == k - 1 and (r["start"] - runs[k - 1]["end"]) * STEP_S < JOIN_S - 1e-9:
            groups[-1].append(k)
        else:
            groups.append([k])
    grow, before, after = (int(round(v / STEP_S)) for v in (GROW_S, PAD_BEFORE_S, PAD_AFTER_S))
    out = []
    for group in groups:
        s, e = runs[group[0]]["start"], runs[group[-1]]["end"]
        prev = runs[group[0] - 1] if group[0] > 0 else None
        nxt = runs[group[-1] + 1] if group[-1] + 1 < len(runs) else None
        if prev is None:
            first = 0
        elif prev["kind"] == KIND_IN:
            first = (prev["end"] + s + 1) // 2                   # another picked stretch: each takes its half of the gap
        else:                                                    # a border only where this stretch and the run that is left could both get to
            a, b = max(prev["end"], s - grow - before), min(s, prev["end"] + grow + after)
            first = border(db, sounding, a, b, towards_end=False) if a < b else prev["end"]
        if nxt is None:
            last = steps
        elif nxt["kind"] == KIND_IN:
            last = (e + nxt["start"] + 1) // 2
        else:
            a, b = max(e, nxt["start"] - grow - before), min(nxt["start"], e + grow + after)
            last = border(db, sounding, a, b, towards_end=True) if a < b else nxt["start"]
        grown = 0
        while s > first and sounding[s - 1] and grown < grow:
            s, grown = s - 1, grown + 1
        grown = 0
        while e < last and sounding[e] and grown < grow:
            e, grown = e + 1, grown + 1
        out.append((max(first, s - before), min(last, e + after)))
    return out


def make_mask(stretches: list[tuple[float, float]], samples: int, rate) -> torch.Tensor:
    """(start, end) in seconds -> [samples] float32: 1 inside the stretches, 0 outside, a raised-cosine fade of
    FADE_S inside each end. Stretches closer than MASK_JOIN_S are one. No fade at the very start or end of the sound."""
    mask = torch.zeros(samples, dtype=torch.float32)
    joined: list[list[int]] = []
    for start, end in sorted(stretches):
        a, b = max(0, int(round(start * rate))), min(samples, int(round(end * rate)))
        if b <= a:
            continue
        if joined and a - joined[-1][1] < math.ceil(round(MASK_JOIN_S * rate, 6)):     # in whole samples: 0.07 * 44100 is 3087.0000000000005
            joined[-1][1] = max(joined[-1][1], b)
        else:
            joined.append([a, b])
    for a, b in joined:
        mask[a:b] = 1.0
        n = min(int(round(FADE_S * rate)), (b - a) // 2)
        if n < 1:
            continue
        ramp = 0.5 * (1.0 - torch.cos(math.pi * (torch.arange(n, dtype=torch.float64) + 0.5) / n)).float()
        if a > 0:
            mask[a:a + n] = ramp
        if b < samples:
            mask[b - n:b] = ramp.flip(0)
    return mask


def pitch_groups(runs: list[dict], hz: np.ndarray):
    """The pitched steps of the runs as one group, or as two when the runs fall into two groups of pitch:
    [(middle, low, high, seconds)], and the value between two groups (0: one group).

    The runs are put in order of their middle pitch. A place is between two neighbours that have a whole number of Hz
    between them (the widgets hold whole Hz). It parts two groups when each side holds GROUP_MIN_S or more and the
    middles of the two sides are GROUP_GAP_SEMITONES or more apart (the middle of a side: the run middle that half of
    its pitched steps lie at or below). One such place is enough: how much longer one side is than the other does not
    count, so a second voice that says two words is found.
    Of several places the one is taken that parts off the most speech over the emptiest stretch: the seconds of the
    smaller side times the square of the clear space, which is the semitones between the two sides when at the
    inner edge of each one part in GROUP_TRIM of the smaller side is left out (a stray run does not close a gap).
    Inside that clear space the widest gap between two neighbours is the place, and the value lies in it: a whole
    number of Hz, the multiple of 5 nearest the middle of the gap when that lies in it.
    The figures handed back are those of the pitched steps of each group, as the report shows them."""
    def group(members):
        v = np.concatenate([hz[r["start"]:r["end"]][hz[r["start"]:r["end"]] > 0] for r in members])
        return float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90)), len(v) * STEP_S

    if not runs:
        return [], 0.0
    ordered = sorted(runs, key=lambda r: r["hz"])
    pitch = [float(r["hz"]) for r in ordered]
    tone = 12.0 * np.log2(np.array(pitch, dtype=np.float64))
    held = np.cumsum(np.array([r["steps"] for r in ordered], dtype=np.int64))        # pitched steps up to and with each run
    total, least = int(held[-1]), int(math.ceil(GROUP_MIN_S / STEP_S - 1e-9))
    places = []                                                                      # (score, first run of the clear space, its last, gap, k)
    for k in range(1, len(ordered)):
        below = int(held[k - 1])
        above = total - below
        if below < least or above < least or math.floor(pitch[k - 1]) + 1 > math.ceil(pitch[k]) - 1:      # no whole number between the two: no place
            continue
        low_middle = tone[int(np.searchsorted(held, (below + 1) // 2))]
        high_middle = tone[int(np.searchsorted(held, below + (above + 1) // 2))]
        if high_middle - low_middle < GROUP_GAP_SEMITONES:
            continue
        trim = min(below, above) // GROUP_TRIM
        a = int(np.searchsorted(held, below - trim))                                 # the highest run of the lower side that counts
        b = int(np.searchsorted(held, below + trim, side="right"))                   # the lowest run of the higher side that counts
        clear = float(tone[b] - tone[a])
        places.append((min(below, above) * STEP_S * clear * clear, a, b, float(tone[k] - tone[k - 1]), k))
    if not places:
        return [group(ordered)], 0.0
    _, a, b, _, _ = max(places, key=lambda p: (p[0], -p[4]))
    at = max((p for p in places if a < p[4] <= b), key=lambda p: (p[3], -p[4]))[4]
    under, over = pitch[at - 1], pitch[at]
    first, last = math.floor(under) + 1, math.ceil(over) - 1                         # the whole numbers between the two: there is one, or it were no place
    between = math.sqrt(under * over)
    value = 5 * round(between / 5)                                                   # a round value, but one that lies between the two
    if not first <= value <= last:
        value = min(last, max(first, round(between)))
    return [group(ordered[:at]), group(ordered[at:])], float(value)


def pitch_chart(runs: list[dict], hz: np.ndarray) -> list[str]:
    """One line per band of two semitones that lies between the lowest and the highest pitch found."""
    v = np.concatenate([hz[r["start"]:r["end"]][hz[r["start"]:r["end"]] > 0] for r in runs])
    per_octave = 12 // BAND_SEMITONES
    band = np.floor(per_octave * np.log2(v / 55.0)).astype(int)
    lines = []
    for b in range(int(band.min()), int(band.max()) + 1):
        seconds = float(np.sum(band == b)) * STEP_S
        marks = "#" * min(MARKS_MAX, int(round(seconds / MARK_S)))
        lines.append(f"  {55.0 * 2 ** (b / per_octave):4.0f} to {55.0 * 2 ** ((b + 1) / per_octave):4.0f} Hz  {marks:<10}  {seconds:.1f} s")
    return lines


def pick_report(*, seconds: float, runs: list[dict], hz: np.ndarray, listed: list[tuple], picked_s: float,
                stretches: int, low: float, high: float) -> str:
    if not runs:
        return (f"BFS Voice Pick: {seconds:.1f} s of sound. No speech with a pitch was found. Nothing is picked.\n"
                "If there is speech in it, raise silence_db: it may count as background now.")
    voiced = sum(r["steps"] for r in runs) * STEP_S
    in_s = sum(r["steps"] for r in runs if r["kind"] == KIND_IN) * STEP_S
    lines = [f"BFS Voice Pick: {seconds:.1f} s of sound, speech with a pitch: {voiced:.1f} s "
             f"(inside {low:g} to {high:g} Hz: {in_s:.1f} s, outside: {voiced - in_s:.1f} s)."]
    if stretches:
        lines.append(f"Picked: {picked_s:.1f} s in {stretches} stretch{'es' if stretches != 1 else ''}, with the sound around the speech "
                     "that belongs to it. Play 'voice' to hear what was picked and 'rest' to hear what was left.")
    else:
        lines.append(f"Nothing was picked: no speech has its middle pitch between {low:g} and {high:g} Hz.")
    lines += ["", f"Pitch, in bands of two semitones (one mark is {MARK_S:g} s):"] + pitch_chart(runs, hz) + [""]
    groups, between = pitch_groups(runs, hz)
    if between:
        (m1, a1, b1, s1), (m2, a2, b2, s2) = groups
        lines.append(f"Two groups of pitch: around {m1:.0f} Hz ({a1:.0f} to {b1:.0f}, {s1:.1f} s) and around {m2:.0f} Hz "
                     f"({a2:.0f} to {b2:.0f}, {s2:.1f} s). To pick only the lower one set pitch_high_hz to {between:g}; "
                     f"only the higher one: pitch_low_hz {between:g}.")
        if round(min(s1, s2) / STEP_S) * GROUP_SMALL < round((s1 + s2) / STEP_S):     # counted in whole steps
            lines.append(f"The smaller group holds only {min(s1, s2):.1f} s. In the chart above two voices show as two heaps with little or "
                         f"nothing in the lines between them: if {between:g} Hz does not lie in those lines, set a value that does. "
                         "One heap that only thins out towards one end is one voice.")
    else:
        m, a, b, s = groups[0]
        lines.append(f"One group of pitch: around {m:.0f} Hz ({a:.0f} to {b:.0f}, {s:.1f} s).")
    lines += ["", "Stretches (start-end, middle pitch):"]
    for start, end, pitch, kind, mixed in listed[:LISTED]:
        tone = f"{pitch:4.0f} Hz" if pitch > 0 else "       "
        lines.append(f"{stamp(start)}-{stamp(end)}  {tone}  {kind}{'  mixed: part of it is outside the range' if mixed else ''}")
    if len(listed) > LISTED:
        lines.append(f"... and {len(listed) - LISTED} more")
    return "\n".join(lines)


def list_stretches(runs: list[dict], hz: np.ndarray, sounding: np.ndarray, mask_steps: np.ndarray) -> list[tuple]:
    """What the report lists: runs of one kind close to each other as one line, and longer sound without pitch.
    (start s, end s, middle pitch or 0, kind, mixed)."""
    listed = []
    k = 0
    while k < len(runs):
        j = k
        while (j + 1 < len(runs) and runs[j + 1]["kind"] == runs[k]["kind"]
               and (runs[j + 1]["start"] - runs[j]["end"]) * STEP_S < JOIN_S - 1e-9):
            j += 1
        v = np.concatenate([hz[r["start"]:r["end"]][hz[r["start"]:r["end"]] > 0] for r in runs[k:j + 1]])
        outside = sum(r["outside"] * r["steps"] for r in runs[k:j + 1]) / len(v)
        listed.append((runs[k]["start"] * STEP_S, runs[j]["end"] * STEP_S, float(np.median(v)), runs[k]["kind"], 0.25 <= outside <= 0.75))
        k = j + 1
    covered = np.zeros(len(sounding), dtype=bool)
    for start, end, *_ in listed:
        covered[int(round(start / STEP_S)):int(round(end / STEP_S))] = True
    for s, e in blocks(sounding & ~covered):
        if (e - s) * STEP_S >= NO_PITCH_S - 1e-9:
            taken = mask_steps[s:e].mean() > 0.5
            listed.append((s * STEP_S, e * STEP_S, 0.0, KIND_NONE_IN if taken else KIND_NONE_OUT, False))
    return sorted(listed)


def pick_problem(pitch_low_hz=None, pitch_high_hz=None, silence_db=None) -> str:
    """'' when the settings can be used, else what is wrong. None: not known yet (a linked input)."""
    given = {"pitch_low_hz": pitch_low_hz, "pitch_high_hz": pitch_high_hz, "silence_db": silence_db}
    for name, value in given.items():
        if value is not None:
            problem = in_range(name, value, PICK_LIMITS, "BFS Voice Pick")
            if problem:
                return problem
    if pitch_low_hz is not None and pitch_high_hz is not None and not pitch_low_hz < pitch_high_hz:
        return f"BFS Voice Pick: pitch_low_hz ({pitch_low_hz:g}) must be below pitch_high_hz ({pitch_high_hz:g})."
    return ""


def pick_voice(wave: torch.Tensor, rate, *, pitch_low_hz: float = 60.0, pitch_high_hz: float = 1000.0, silence_db: float = 35.0) -> dict:
    """One sound [channels, samples] -> {"voice": the picked speech, silence elsewhere; "rest": everything else
    (voice + rest is the input); "pick": {"mask" [samples], "sample_rate", "level", "middle_hz", "stretches"}; "report"}.

    The pitch is read from the average of the channels and the same mask goes on every channel. The input is not changed."""
    problem = pick_problem(pitch_low_hz, pitch_high_hz, silence_db)
    if problem:
        raise ValueError(problem)
    rate = usable_rate(rate, "BFS Voice Pick")
    x = wave if wave.dtype in (torch.float32, torch.float64) else wave.float()
    if not bool(torch.isfinite(x).all()):
        raise ValueError("BFS Voice Pick: the sound holds values that are not numbers (a broken file or a failed separation).")
    samples = x.shape[-1]
    mono = x.detach().to("cpu", torch.float32)
    mono = mono.flatten(0, -2).mean(0) if mono.dim() > 1 else mono
    steps = step_count(samples, rate)
    at_16k = to_pitch_rate(mono, rate)
    db = step_levels(at_16k, steps)
    sounding = sounding_steps(db, silence_db)
    hz = yin(at_16k, steps) if at_16k.numel() >= PITCH_FRAME and steps else np.zeros(steps, dtype=np.float32)
    hz = np.where(sounding, hz, 0.0)                             # below the pause threshold there is no pitch, whatever was read
    runs = find_runs(hz, float(pitch_low_hz), float(pitch_high_hz))
    picked = pick_stretches(runs, db, sounding)
    in_seconds = [(0.0 if s == 0 else (s - 0.5) * STEP_S, samples / rate if e == steps else (e - 0.5) * STEP_S) for s, e in picked]
    mask = make_mask(in_seconds, samples, rate)
    voice = x * mask.to(device=x.device, dtype=x.dtype)
    rest = x - voice
    on = mask > 0.5
    level = float(mono[on].double().pow(2).mean().sqrt()) if bool(on.any()) else 0.0
    inside = [hz[r["start"]:r["end"]][hz[r["start"]:r["end"]] > 0] for r in runs if r["kind"] == KIND_IN]
    middle = float(np.median(np.concatenate(inside))) if inside else 0.0
    mask_steps = np.zeros(steps, dtype=np.float32)
    for s, e in picked:
        mask_steps[s:e] = 1.0
    listed = list_stretches(runs, hz, sounding, mask_steps)
    report = pick_report(seconds=samples / rate, runs=runs, hz=hz, listed=listed, picked_s=float(on.sum()) / rate,
                         stretches=len(blocks(on.numpy())), low=float(pitch_low_hz), high=float(pitch_high_hz))
    return {"voice": voice, "rest": rest, "report": report,
            "pick": {"mask": mask, "sample_rate": rate if rate != int(rate) else int(rate), "level": level, "middle_hz": middle,
                     "stretches": [entry[:4] for entry in listed]}}


def one_sound(audio, node: str) -> tuple[torch.Tensor, float]:
    """The sound of an AUDIO as [channels, samples] and its rate. A batch of more than one sound stops, and so does
    what is no sound at all (no channel, or more than batch, channels and samples)."""
    wave = audio["waveform"]
    if wave.dim() == 3:
        if wave.shape[0] == 0:
            raise ValueError(f"{node}: the audio holds no sound (an empty batch).")
        if wave.shape[0] != 1:
            raise ValueError(f"{node} takes one sound at a time; this is a batch of {wave.shape[0]}.")
        wave = wave[0]
    elif wave.dim() == 1:
        wave = wave[None]
    if wave.dim() != 2 or wave.shape[0] == 0:
        raise ValueError(f"{node}: the audio is no sound this node can use: its waveform has the shape {list(audio['waveform'].shape)}, "
                         "and [batch, channels, samples] with one channel or more is expected.")
    return wave, usable_rate(audio["sample_rate"], node)


class BFSVoicePick:
    """Picks the stretches of one voice by its pitch."""

    @classmethod
    def INPUT_TYPES(cls):
        (low_min, low_max), (high_min, high_max), (db_min, db_max) = (PICK_LIMITS[k] for k in ("pitch_low_hz", "pitch_high_hz", "silence_db"))
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "The voice track to pick from: the vocals of a separation node (Mel-Band RoFormer Sampler), or a clean recording."}),
            "pitch_low_hz": ("FLOAT", {"default": 60.0, "min": low_min, "max": low_max, "step": 5.0, "round": 1.0, "tooltip": "Speech whose middle pitch is at or above this is picked. With the defaults (60 to 1000) all speech is picked. The report shows the pitch of every stretch and proposes a value when it finds two voices."}),
            "pitch_high_hz": ("FLOAT", {"default": 1000.0, "min": high_min, "max": high_max, "step": 5.0, "round": 1.0, "tooltip": "Speech whose middle pitch is at or below this is picked. To pick the lower of two voices set this between them; to pick the higher one set pitch_low_hz there."}),
            "silence_db": ("FLOAT", {"default": 35.0, "min": db_min, "max": db_max, "step": 1.0, "tooltip": "How much quieter than the voice a moment must be to count as a pause. Sound below that is never picked. Lower it if background sound is picked along with the voice."}),
        }}

    RETURN_TYPES = ("AUDIO", "AUDIO", "BFS_VOICE_PICK", "STRING")
    RETURN_NAMES = ("voice", "rest", "pick", "report")
    OUTPUT_TOOLTIPS = (
        "The picked speech, silence everywhere else. Same length, rate and channels. Connect to BFS Voice Convert, and to Preview Audio to hear what will be replaced.",
        "Everything that was not picked. voice and rest added together are the input again.",
        "Where the voice was picked. Connect to BFS Voice Join.",
        "The pitch found in the sound, every stretch with its pitch and whether it was picked. Connect to Preview as Text.",
    )
    FUNCTION = "pick"
    CATEGORY = "BFS/voice"
    DESCRIPTION = ("Picks the stretches of one voice out of a voice track by its pitch, to replace that voice and leave the others alone. "
                   "With the defaults all speech is picked; the report shows the pitch that was found and proposes the value to set when there are two voices.")

    @classmethod
    def VALIDATE_INPUTS(cls, pitch_low_hz=None, pitch_high_hz=None):
        return pick_problem(pitch_low_hz, pitch_high_hz) or True

    def pick(self, audio, pitch_low_hz, pitch_high_hz, silence_db):
        wave, rate = one_sound(audio, "BFS Voice Pick")
        result = pick_voice(wave, rate, pitch_low_hz=float(one(pitch_low_hz)), pitch_high_hz=float(one(pitch_high_hz)), silence_db=float(one(silence_db)))
        lines = result["report"].splitlines()                    # the second line says what was picked; with no speech the first says so
        print(f"[BFSNodes] Voice Pick: {lines[1] if lines[1].startswith(('Picked', 'Nothing was picked')) else lines[0].split(': ', 1)[1]}")
        return ({**audio, "waveform": result["voice"][None]}, {**audio, "waveform": result["rest"][None]}, result["pick"], result["report"])


# ================================================================ BFS Voice Convert

CONVERT_LIMITS = {"new_voice_hz": (0.0, 1000.0), "semitones": (-24, 24), "index_rate": (0.0, 1.0), "protect": (0.0, 0.5), "max_minutes": (1, 180)}
SHIFT_TO_VOICE, SHIFT_BY_HAND = "to the new voice", "semitones"
APPLIO_SETTING = "BFS_APPLIO_FOLDER"                # where Applio is: set on the server, never in a workflow
APPLIO_BUILT_IN = "/workspace/vc_test/applio"       # where the node looks on Linux and macOS when nothing is set
PYTHON_PLACES = (".venv/bin/python", ".venv/Scripts/python.exe", "env/python.exe")     # the last: what Applio's own Windows installer makes
# what must not reach Applio's own Python: the pins of the image's Python, that Python itself, and whatever Applio reads
ENV_DROPPED = ("UV_CONSTRAINT", "PIP_CONSTRAINT", "UV_OVERRIDE", "VIRTUAL_ENV", "HF_HUB_ENABLE_HF_TRANSFER", "PYTHONPATH", "PYTHONHOME", "LD_PRELOAD")
ENV_DROPPED_START = "APPLIO_"
FAISS_LINE = "An error occurred reading the FAISS index"     # Applio prints this, converts without the index and ends as if all were well
KEPT_LINES = 20                 # of Applio's output, for the message when it fails
POLL_S = 0.25                   # how often a running program is looked at
END_WAIT_S = 10.0
MAX_SHIFT = 24                  # Applio's --pitch goes this far
MIN_PITCHED_S = 0.3             # less speech with a pitch than this: nothing to go by
MIN_VOICE_VALUES = 100          # pitch values of the training clips needed
LENGTH_SLACK_S = 0.25           # Applio's result may differ from the input by this much
SILENT = 1e-4                   # a level below this is silence
NOTHING = 1e-6                  # a peak below this: there is nothing in the sound
MEMORY_TO_FREE = 4 * 1024 ** 3
PIECE_MAX_S = 30.0              # the most sound Applio is handed in one run. Applio (804d930) cuts a sound by itself when it is longer than
                                # 31.99 s (small graphics cards) or 40.99 s, and what follows such a cut can come back 10 ms early
PIECE_CONTEXT_S = 1.0           # each piece is handed over with this much of the sound before and after it, which is thrown away again
PIECE_SEARCH_S = 8.0            # where a piece must end, the place to cut is looked for in the last 8 s it may hold, less PIECE_EDGE_S
PIECE_REST_S = 2.0              # a cut never leaves less than this for the last piece
PIECE_EDGE_S = 0.10             # an end of a piece that lies in silence keeps this much of the silence
CUTS_LISTED = 20                # cuts where two pieces meet (no silence of more than twice PIECE_EDGE_S there), named in the report
# Applio's own embedders besides contentvec (its default): a voice trained with one of these is converted with it
EMBEDDERS = ("spin", "spin-v2", "chinese-hubert-base", "japanese-hubert-base", "korean-hubert-base")


# ---------------------------------------------------------------- ComfyUI and the clock, behind functions tests replace

def _check_interrupt() -> None:
    try:
        import comfy.model_management as mm
    except Exception:
        return
    mm.throw_exception_if_processing_interrupted()


def _now() -> float:
    return time.monotonic()


def _temp_root() -> str:
    """ComfyUI's temp folder; the system's when ComfyUI cannot be asked, and the console says so."""
    try:
        import folder_paths
        return folder_paths.get_temp_directory()
    except Exception as e:
        root = tempfile.gettempdir()
        print(f"[BFSNodes] Voice nodes: ComfyUI's temp folder could not be asked for ({e!r}); the work files go into '{root}'.")
        return root


def _free_memory() -> None:
    """Asks ComfyUI to make room on the graphics card: Applio is a program of its own and needs some. When that
    cannot be done the console says so and Applio is started all the same."""
    try:
        import comfy.model_management as mm
        mm.free_memory(MEMORY_TO_FREE, mm.get_torch_device())
    except Exception as e:
        print(f"[BFSNodes] Voice Convert: ComfyUI could not be asked to free memory on the graphics card ({e!r}); Applio is started all the same.")


# ---------------------------------------------------------------- finding Applio and the voice

def typed(text) -> str:
    """What was typed, without the quotes and spaces around it."""
    return str(text or "").strip().strip("\"'").strip()


def bare(name: str) -> bool:
    """A plain file or folder name: nothing that leads elsewhere."""
    return bool(name) and name not in (".", "..") and not any(c in name for c in "/\\:")


def applio_place(environ=None, posix=None) -> tuple[str, str]:
    """(the folder Applio is in, where that comes from). Set on the server, never in a workflow: a value of a workflow
    would choose the program that is started. Read when the node runs."""
    environ = os.environ if environ is None else environ
    posix = os.name == "posix" if posix is None else posix
    value = typed(environ.get(APPLIO_SETTING, ""))
    if value:
        folder = os.path.expanduser(value)
        if not os.path.isabs(folder):
            raise ValueError(f"BFS Voice Convert: {APPLIO_SETTING} ('{value}') must be the full path of the folder Applio is installed in.")
        return os.path.normpath(folder), f"set by {APPLIO_SETTING}"
    if posix:
        return APPLIO_BUILT_IN, f"the built-in place; set {APPLIO_SETTING} to use another"
    raise ValueError(f"BFS Voice Convert: where Applio is installed is not set. Set the environment variable {APPLIO_SETTING} "
                     "to the folder Applio is installed in (the one with core.py), then start ComfyUI again.")


def find_python(folder: str) -> str:
    """Applio's own Python in its folder; '' when it is not there."""
    for place in PYTHON_PLACES:
        path = os.path.join(folder, *place.split("/"))
        if os.path.isfile(path):
            return path
    return ""


def voice_files(voice_dir: str, voice: str) -> list[tuple[int, int, str]]:
    """The voice files of a training, (epochs, steps, name), the longest trained last. G_ and D_ files are training
    state, not a voice."""
    pattern = re.compile(rf"^{re.escape(voice)}_(\d+)e_(\d+)s\.pth$")
    try:
        names = os.listdir(voice_dir)
    except OSError:
        return []
    found = [(int(m.group(1)), int(m.group(2)), n) for n in names if (m := pattern.match(n)) and os.path.isfile(os.path.join(voice_dir, n))]
    return sorted(found)


def find_voice(applio_folder, voice, voice_file, index_rate) -> dict:
    """Where everything for a conversion is: {"folder", "python", "voice", "dir", "pth", "index" ('' when index_rate is 0),
    "embedder" ('' for Applio's usual one)}.
    Whatever is missing stops with a message that names it and says what is there."""
    node = "BFS Voice Convert"
    folder = typed(applio_folder)
    folder = os.path.normpath(os.path.abspath(os.path.expanduser(folder))) if folder else ""
    if not folder or not os.path.isfile(os.path.join(folder, "core.py")):
        raise ValueError(f"{node}: there is no Applio in '{folder}' (no core.py). Set the environment variable {APPLIO_SETTING} "
                         "to the folder Applio is installed in, then start ComfyUI again.")
    python = find_python(folder)
    if not python:
        raise ValueError(f"{node}: Applio's own Python was not found in '{folder}' (looked for {', '.join(PYTHON_PLACES[:-1])} and {PYTHON_PLACES[-1]}). "
                         "Install Applio with its own Python first.")
    logs = os.path.join(folder, "logs")
    try:
        voices = sorted(n for n in os.listdir(logs) if os.path.isdir(os.path.join(logs, n)) and voice_files(os.path.join(logs, n), n))
    except OSError:
        voices = []
    voice = typed(voice)
    if not voice:
        if not voices:
            raise ValueError(f"{node}: no trained voice in '{logs}'. Train one with Applio first.")
        if len(voices) > 1:
            raise ValueError(f"{node}: there are {len(voices)} voices in '{logs}' ({', '.join(voices)}). Type one of them into voice.")
        voice = voices[0]
    voice_dir = os.path.join(logs, voice)
    if not bare(voice) or not os.path.isdir(voice_dir):
        raise ValueError(f"{node}: the voice '{voice}' is not in '{logs}'. There: {', '.join(voices) or 'no voice'}.")
    files = voice_files(voice_dir, voice)
    if not files:
        raise ValueError(f"{node}: no voice file in '{voice_dir}' (looked for {voice}_NNNe_NNNs.pth). Has the training finished?")
    wanted = typed(voice_file)
    if wanted:
        if not bare(wanted) or wanted not in [n for _, _, n in files]:
            raise ValueError(f"{node}: '{wanted}' is not in '{voice_dir}'. There: {', '.join(n for _, _, n in files)}.")
        pth = os.path.join(voice_dir, wanted)
    else:
        pth = os.path.join(voice_dir, files[-1][2])
    index = ""
    if index_rate is not None and index_rate > 0:
        index = os.path.join(voice_dir, f"{voice}.index")
        if not os.path.isfile(index):
            others = sorted(n for n in os.listdir(voice_dir) if n.endswith(".index") and os.path.isfile(os.path.join(voice_dir, n)))
            if len(others) != 1:
                raise ValueError(f"{node}: the voice '{voice}' has no index file ({voice}.index) in '{voice_dir}'. Make it in Applio, "
                                 "or set index_rate to 0 to convert without it.")
            index = os.path.join(voice_dir, others[0])
        if "trained" in index:
            raise ValueError(f"{node}: the path of the index file holds the word 'trained' ('{index}'). Applio looks for another file "
                             "then and converts without the index. Rename the folder or the voice.")
    embedder = voice_embedder(voice_dir)
    if embedder == "contentvec":
        embedder = ""                                            # Applio's default: nothing is passed, the command stays as it was
    elif embedder and embedder not in EMBEDDERS:
        raise ValueError(f"{node}: the voice '{voice}' was trained with an embedder of its own ('{embedder}', says model_info.json in "
                         f"'{voice_dir}'). The node can pass on only Applio's own embedders ({', '.join(EMBEDDERS)}). "
                         "Convert with this voice in Applio itself.")
    return {"folder": folder, "python": python, "voice": voice, "dir": voice_dir, "pth": pth, "index": index, "embedder": embedder}


def voice_embedder(voice_dir: str) -> str:
    """The embedder the voice was trained with, as Applio's training noted it in model_info.json; '' when the file is
    not there, cannot be read or names none."""
    try:
        with open(os.path.join(voice_dir, "model_info.json"), encoding="utf-8") as fh:
            info = json.load(fh)
    except Exception:
        return ""
    name = info.get("embedder_model") if isinstance(info, dict) else None
    return name.strip() if isinstance(name, str) else ""


def applio_env(environ, folder: str) -> dict:
    """The environment Applio's Python is started with: ComfyUI's without what belongs to ComfyUI's own Python and
    without anything Applio would read, plus where Applio keeps its settings. `environ` is not changed."""
    env = {k: v for k, v in environ.items() if k not in ENV_DROPPED and not k.startswith(ENV_DROPPED_START)}
    env["APPLIO_CONFIG_DIR"] = os.path.join(os.path.dirname(os.path.abspath(folder)), "applio-config")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def voice_pitch(voice_dir: str) -> float:
    """The middle pitch of the new voice: the median of the pitch Applio read from its training clips
    (f0_voiced/*.npy, Hz per step, 0 where there is none)."""
    folder = os.path.join(voice_dir, "f0_voiced")
    values = []
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".npy"))
    except OSError:
        names = []
    for name in names:
        try:
            v = np.asarray(np.load(os.path.join(folder, name), allow_pickle=False), dtype=np.float64).ravel()
        except Exception:
            continue                                             # not a plain array of numbers: not opened
        values.append(v[np.isfinite(v) & (v > 0)])
    pitch = np.concatenate(values) if values else np.zeros(0)
    if len(pitch) < MIN_VOICE_VALUES:
        raise ValueError(f"BFS Voice Convert: new_voice_hz is 0, and the pitch files of the voice's training clips are not in '{folder}'. "
                         "Set new_voice_hz to the middle pitch of the new voice (BFS Voice Pick's report on a recording of it shows that), "
                         "or choose pitch_shift 'semitones'.")
    return float(np.median(pitch))


def shift_for(old_hz: float, new_hz: float) -> tuple[int, bool]:
    """Whole semitones from the pitch of the speech to the pitch of the new voice, and whether Applio's limit cut it."""
    n = int(round(12.0 * math.log2(new_hz / old_hz)))
    return max(-MAX_SHIFT, min(MAX_SHIFT, n)), abs(n) > MAX_SHIFT


# ---------------------------------------------------------------- running a program

class TookTooLong(Exception):
    def __init__(self, lines):
        super().__init__("the program took too long")
        self.lines = lines


def end_program(proc) -> None:
    """Ends a program that is still running, with whatever it started (on Linux), and waits until it is gone."""
    if proc.poll() is None:
        try:
            if os.name == "posix":
                import signal
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=END_WAIT_S)
    except Exception:
        pass


def run_program(argv: list, cwd: str, env: dict, max_seconds: float, label: str, watch: tuple = (), program: str = "Applio's Python"):
    """Runs a program (never through a shell) and waits for it -> (exit code, its last lines, seconds, which of the
    `watch` texts it printed). Every line it prints goes to the console. Cancelling the run in ComfyUI or passing
    max_seconds ends the program; TookTooLong carries its last lines. `program`: what it is called in the message
    when it cannot be started."""
    extra = {"start_new_session": True} if os.name == "posix" else {}      # a group of its own, so that all of it can be ended
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **extra)
    except OSError as e:
        raise ValueError(f"BFS {label}: {program} could not be started ('{argv[0]}': {e}).") from None
    lines: list[str] = []
    seen: set[str] = set()

    def read():                                                  # takes every line, so that a full pipe never holds the program up
        for raw in proc.stdout:
            whole = raw.decode("utf-8", "replace")
            seen.update(text for text in watch if text in whole)  # in all of it: a progress bar may be written over the text
            line = whole.rstrip().rsplit("\r", 1)[-1].strip()    # of a progress bar the last state
            if not line:
                continue
            lines.append(line)
            del lines[:-KEPT_LINES]
            try:
                print(f"[BFSNodes] {label} | {line}")
            except Exception:                                    # a console that cannot show a letter: the reading must go on,
                pass                                             # or the pipe fills and the program stands still

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    start = _now()
    try:
        while True:
            try:
                proc.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                pass
            _check_interrupt()
            if _now() - start > max_seconds:
                raise TookTooLong(lines)
    except BaseException:
        end_program(proc)
        raise
    finally:
        reader.join(timeout=END_WAIT_S)
        proc.stdout.close()
    return proc.returncode, list(lines), _now() - start, seen


def write_wav16(path: str, wave: torch.Tensor, rate) -> None:
    """One channel [samples], or several [channels, samples], as a 16-bit WAV. A sound above full scale is turned
    down first, all channels alike, not clipped."""
    x = wave.detach().to("cpu", torch.float32)
    peak = float(x.abs().max()) if x.numel() else 0.0
    if peak > 1.0:
        x = x / peak
    pcm = (x * 32767.0).round().clamp(-32767, 32767).to(torch.int16)
    with wave_file.open(path, "wb") as w:
        w.setnchannels(1 if pcm.dim() == 1 else pcm.shape[0])
        w.setsampwidth(2)
        w.setframerate(int(round(rate)))
        w.writeframes((pcm if pcm.dim() == 1 else pcm.t().contiguous()).numpy().astype("<i2").tobytes())      # sample by sample, channel after channel


def read_sound(path: str) -> tuple[torch.Tensor, int]:
    """The sound of a file as float32 [channels, samples] and its rate. Anything that is no sound raises."""
    import av
    with av.open(path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp")             # float planes; rate and channels stay the file's
        parts, rate = [], 0
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray())
                rate = rate or int(out.sample_rate)
        for out in resampler.resample(None):
            parts.append(out.to_ndarray())
            rate = rate or int(out.sample_rate)
    if not parts or not rate:
        raise ValueError("no sound in the file")
    return torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32, copy=False)), rate


# ---------------------------------------------------------------- a long sound in pieces

def plan_pieces(mono: torch.Tensor, rate) -> list[tuple[int, int]]:
    """Where one channel [samples] is cut for Applio: (start, end) in samples, in order, never overlapping.

    A sound of up to PIECE_MAX_S is one piece, the whole of it. A longer one is cut so that no piece with its
    PIECE_CONTEXT_S before and after is longer than that. A piece begins PIECE_EDGE_S before sound and ends
    PIECE_EDGE_S after sound: silence between two pieces is not converted at all. Where a piece must end, the cut is
    the middle of the longest silence in the last PIECE_SEARCH_S it may hold, less the PIECE_EDGE_S it keeps after
    its sound, and with no silence there the middle of the quietest 10 ms. Where the silence at the cut is no longer
    than twice PIECE_EDGE_S, or there is none, the two pieces meet; else each keeps its PIECE_EDGE_S of it, however
    little of that silence was looked at. Silence: a 10 ms step whose peak is at most NOTHING."""
    n = int(mono.numel())
    if n <= int(PIECE_MAX_S * rate):
        return [(0, n)]
    h = max(1, int(round(rate * STEP_S)))
    steps = -(-n // h)
    x = torch.nn.functional.pad(mono.detach().to("cpu", torch.float32), (0, steps * h - n)).view(steps, h)
    loud = (x.abs().amax(dim=1) > NOTHING).numpy()
    power = x.double().pow(2).mean(dim=1).numpy()
    where = np.flatnonzero(loud)
    if not len(where):
        return []
    edge = int(round(PIECE_EDGE_S / STEP_S)) * h
    own = int((PIECE_MAX_S - 2 * PIECE_CONTEXT_S) * rate)       # the most a piece may hold of its own
    search, rest = int(PIECE_SEARCH_S * rate), int(PIECE_REST_S * rate)
    last = min(n, (int(where[-1]) + 1) * h + edge)              # where the last piece ends
    start = max(0, int(where[0]) * h - edge)
    pieces = []
    while last - start > own:
        lo, hi = (start + own - search) // h, min(start + own - edge, last - rest) // h     # up to where a piece can still keep its silence after the sound
        silent = blocks(~loud[lo:hi])
        if silent:
            s, e = max(silent, key=lambda b: (b[1] - b[0], -b[0]))          # the longest silence, the first of equals
            cut = (2 * lo + s + e) * h // 2
        else:
            cut = (lo + int(np.argmin(power[lo:hi]))) * h + h // 2
        before = where[where <= (cut - 1) // h]                 # sound before the cut: there always is some
        after = where[where >= cut // h]                        # and after it: `rest` of it at least
        end, begin = (int(before[-1]) + 1) * h + edge, int(after[0]) * h - edge
        if end > begin:                                         # less than twice PIECE_EDGE_S of silence at the cut, or none: the two pieces meet at the cut
            end = begin = cut
        pieces.append((start, end))
        start = begin
    pieces.append((start, last))
    return pieces


def handed(piece: tuple[int, int], samples: int, rate) -> tuple[int, int]:
    """The stretch (start, end) in samples that Applio is handed for a piece: the piece and up to PIECE_CONTEXT_S of
    the sound before and after it."""
    context = int(PIECE_CONTEXT_S * rate)
    return max(0, piece[0] - context), min(samples, piece[1] + context)


def piece_weight(k: int, pieces: list[tuple[int, int]], samples: int, rate, rate_out) -> tuple[int, torch.Tensor]:
    """Where piece k's result goes in the finished sound (the first sample at rate_out), and the weight of each of its
    samples: 1 inside the piece, 0 in what was handed along before and after it. Two pieces that touch cross over
    FADE_S around the cut and their weights add up to 1 there; an end in silence fades over FADE_S inside the piece;
    the very start and end of the sound have no fade."""
    a, b = pieces[k]
    first, end = handed(pieces[k], samples, rate)
    to = lambda s: int(round(s * rate_out / rate))
    at, length = to(first), to(end) - to(first)
    A, B = to(a) - at, to(b) - at
    half = max(1, int(round(FADE_S * rate_out / 2)))
    ramp = (0.5 * (1.0 - torch.cos(torch.pi * (torch.arange(2 * half, dtype=torch.float64) + 0.5) / (2 * half)))).float()
    rise, fall = torch.ones(length), torch.ones(length)
    if a > 0:                                                    # not the start of the sound
        lo = A - half if k > 0 and pieces[k - 1][1] == a else A  # touching the piece before: around the cut; else inside this piece
        rise[:lo] = 0.0
        rise[lo:lo + 2 * half] = ramp
    if b < samples:                                              # not the end of the sound
        hi = B + half if k + 1 < len(pieces) and pieces[k + 1][0] == b else B
        fall[hi:] = 0.0
        fall[hi - 2 * half:hi] = ramp.flip(0)
    return at, rise * fall


def took_too_long(max_seconds: float, at: str, lines: list) -> ValueError:
    last = "\n".join(lines) or "(it printed nothing)"
    return ValueError(f"BFS Voice Convert: stopped after {max_seconds / 60:g} minutes (max_minutes){at}. Applio was ended. Its last lines:\n{last}")


STOP_FROM_PIECE = 4             # the early stop is tried before this piece and before every later one: three pieces are done then
STOP_PACE = 0.8                 # ... while few pieces are done, only when the pieces left do not fit even at this share of the fastest piece's time
STOP_FULL_FROM_PIECE = 8        # from this piece on (seven are done) at the fastest piece's whole time
STOP_MORE = 1.25                # the value the stop names: all pieces at the mean time of those done, times this


def least_seconds(times: list, sizes: list, coming: list) -> float:
    """The least the pieces still to come can take, judged by the pieces that are done. `times`: the seconds each
    finished piece took; `sizes`: how much sound each of them was; `coming`: how much each piece to come is.
    A piece as long as a finished one, or longer, takes at least as long as that one; a shorter one at least its share
    of it. Of the finished pieces the one that says least counts: the first start is often the slowest."""
    return sum(min(t * min(1.0, n / m) for t, m in zip(times, sizes)) for n in coming)


def too_slow(max_seconds: float, count: int, times: list, need: float, left: float, pace: float) -> ValueError:
    """The stop before the next piece is started: the pieces that are left do not fit into the time that is left
    (`left`). `need`: what they take when each takes `pace` (STOP_PACE or 1) of what the pieces done say it takes at
    the least (`pace` times their least_seconds). `times`: the seconds each finished piece took. The value it names
    is an estimate, not a promise: all pieces at the mean time of the pieces done, and STOP_MORE times that."""
    done, rest = len(times), count - len(times)
    at = f"even at {pace:.0%} of" if pace < 1 else "at"
    whole = math.ceil(sum(times) / done * count / 60)                     # minutes for all pieces at the pace so far
    wanted, most = math.ceil(sum(times) / done * count * STOP_MORE / 60), CONVERT_LIMITS["max_minutes"][1]
    minutes = lambda n: f"{n:g} minute{'' if n == 1 else 's'}"
    about = f"At the pace so far all {count} pieces take about {minutes(whole)}"
    guess = "This is an estimate from the pieces done: pieces longer than those take longer."
    if wanted <= most:
        advice = f"{about}. Set max_minutes to {wanted} or more ({STOP_MORE - 1:.0%} above that) and queue again. {guess}"
    elif whole <= most:
        advice = f"{about}. Set max_minutes to {most}, the most it can be set to, and queue again: that leaves less than {STOP_MORE - 1:.0%} to spare. {guess}"
    else:
        advice = f"{about}, more than max_minutes can be set to ({most}): convert a shorter recording."
    return ValueError(f"BFS Voice Convert: stopped before piece {done + 1} of {count}, because by the pieces done the time is not enough: the {done} "
                      f"pieces done took {sum(times):.0f} s, the {rest} that {'is' if rest == 1 else 'are'} left {'takes' if rest == 1 else 'take'} "
                      f"{need / 60:.1f} minutes {at} the time of the fastest of them, and {left / 60:.1f} of the "
                      f"{minutes(max_seconds / 60)} (max_minutes) are left. The pieces converted so far are not kept. {advice}")


def run_piece(x: torch.Tensor, rate, found: dict, work: str, k: int, pieces: list[tuple[int, int]], whole_rate, *, shift: int,
              index_rate: float, protect: float, seconds_left: float, max_seconds: float):
    """One run of Applio's command line for piece k: x is what it is handed (the piece with the sound around it), one
    channel [samples] -> (what Applio wrote, one channel [samples], not fitted; its rate; Applio's last lines).

    Applio can fail and still end as if all were well, so the result is judged by the file it wrote. Every piece has
    files of its own (in_001.wav, out_001.wav, ...): what an earlier piece wrote cannot pass for a later one."""
    node = "BFS Voice Convert"
    many = len(pieces) > 1
    where = f" for piece {k + 1} of {len(pieces)} ({stamp(pieces[k][0] / whole_rate)}-{stamp(pieces[k][1] / whole_rate)})" if many else ""
    seconds_in = x.numel() / rate
    src, dst = os.path.join(work, f"in_{k + 1:03d}.wav"), os.path.join(work, f"out_{k + 1:03d}.wav")
    write_wav16(src, x, rate)
    argv = [found["python"], "core.py", "infer", "--input-path", src, "--output-path", dst, "--pth-path", found["pth"],
            "--index-path", found["index"], "--pitch", str(int(shift)), "--index-rate", f"{index_rate:g}",
            "--protect", f"{protect:g}", "--f0-method", "rmvpe", "--export-format", "WAV"]
    if found.get("embedder") in EMBEDDERS:                       # only one of Applio's own names, never a text as it was read
        argv += ["--embedder-model", found["embedder"]]
    try:
        code, lines, took, seen = run_program(argv, found["folder"], applio_env(os.environ, found["folder"]), seconds_left,
                                              "Voice Convert", watch=(FAISS_LINE,))
    except TookTooLong as e:
        raise took_too_long(max_seconds, f", at piece {k + 1} of {len(pieces)}" if many else "", e.lines) from None
    last = "\n".join(lines) or "(it printed nothing)"
    sound = None
    if code == 0 and os.path.isfile(dst):
        try:
            sound, rate_out = read_sound(dst)
        except Exception:
            sound = None
    if sound is None or not sound.numel() or not bool(torch.isfinite(sound).all()):
        raise ValueError(f"{node}: Applio wrote no sound{where} (it ended with code {code} after {took:.0f} s). Its last lines:\n{last}")
    if seen:
        raise ValueError(f"{node}: Applio could not read the index file and would have converted without it. Its last lines:\n{last}")
    out = sound.mean(0)
    if abs(out.numel() / rate_out - seconds_in) > LENGTH_SLACK_S:
        raise ValueError(f"{node}: Applio wrote {out.numel() / rate_out:.1f} s of sound for {seconds_in:.1f} s given{where}. Its last lines:\n{last}")
    level = lambda v: float(v.double().pow(2).mean().sqrt()) if v.numel() else 0.0
    if level(x) > SILENT and level(out) < SILENT:
        raise ValueError(f"{node}: Applio wrote silence for speech{where}. Its last lines:\n{last}")
    return out, rate_out, lines


def convert_voice(wave: torch.Tensor, rate, found: dict, *, shift: int, index_rate: float, protect: float, max_seconds: float):
    """One channel [samples] through Applio's command line -> (the same speech in the new voice [samples] at Applio's
    rate, that rate, Applio's last lines, seconds). As long as the input: made up with silence or cut at the END.

    A sound of up to PIECE_MAX_S goes to Applio whole. A longer one is cut (plan_pieces), and every piece is converted
    in a run of its own and put back at its own place: Applio cuts a long sound by itself, and what follows such a cut
    can come back early. One scale, one shift and one clock (max_seconds) for all pieces. After the first piece the
    console says what all pieces take at that pace; from piece STOP_FROM_PIECE on no piece is started when the pieces
    that are left do not fit into the time that is left, each counted at the time of the fastest piece so far, and
    before piece STOP_FULL_FROM_PIECE at only STOP_PACE of it (least_seconds, too_slow). That is a judgement from the
    pieces done, not a certainty: pieces to come that are faster than every piece so far would have fitted."""
    x = wave.detach().to("cpu", torch.float32)
    x = x.flatten(0, -2).mean(0) if x.dim() > 1 else x
    pieces = plan_pieces(x, rate)                                # on the sound as given: the node plans on the same for its report
    peak = float(x.abs().max()) if x.numel() else 0.0
    if peak > 1.0:
        x = x / peak                                             # one scale for all pieces, not one per piece
    root = _temp_root()
    os.makedirs(root, exist_ok=True)
    work = tempfile.mkdtemp(prefix="bfs_voice_convert_", dir=root)      # a folder of its own: nothing of an earlier run is in it
    spans = [handed(piece, x.numel(), rate) for piece in pieces]
    sizes = [end - first for first, end in spans]                # what Applio is handed for each piece
    start, out, rate_out, lines, times = _now(), None, 0, [], []
    try:
        for k, piece in enumerate(pieces):
            _check_interrupt()                                   # a cancel between two pieces starts nothing new
            left = max_seconds - (_now() - start)
            if left <= 0:
                raise took_too_long(max_seconds, f", at piece {k + 1} of {len(pieces)}", lines)
            if k >= STOP_FROM_PIECE - 1:                         # three pieces done: the first start and one more say too little
                pace = STOP_PACE if k < STOP_FULL_FROM_PIECE - 1 else 1.0     # few pieces done: only what is clearly too slow
                need = pace * least_seconds(times, sizes[:k], sizes[k:])
                if need > left:
                    raise too_slow(max_seconds, len(pieces), times, need, left, pace)
            if len(pieces) > 1:
                print(f"[BFSNodes] Voice Convert: piece {k + 1} of {len(pieces)} ({stamp(piece[0] / rate)}-{stamp(piece[1] / rate)})")
            first, end = spans[k]
            began = _now()
            sound, rate_k, lines = run_piece(x[first:end], rate, found, work, k, pieces, rate, shift=shift, index_rate=index_rate,
                                             protect=protect, seconds_left=left, max_seconds=max_seconds)
            times.append(_now() - began)
            if k == 0 and len(pieces) > 1:
                minutes = math.ceil(times[0] * len(pieces) / 60)
                print(f"[BFSNodes] Voice Convert: the first piece took {times[0]:.0f} s. At that pace all {len(pieces)} pieces take about "
                      f"{minutes} minute{'' if minutes == 1 else 's'}; max_minutes is {max_seconds / 60:g}.")
            if out is None:
                rate_out, out = rate_k, torch.zeros(int(round(x.numel() * rate_k / rate)))
            elif rate_k != rate_out:
                last = "\n".join(lines) or "(it printed nothing)"
                raise ValueError(f"BFS Voice Convert: Applio wrote piece {k + 1} at {rate_k} Hz and the first one at {rate_out} Hz. Its last lines:\n{last}")
            at, weight = piece_weight(k, pieces, x.numel(), rate, rate_out)
            n = weight.numel()
            got = sound[:n] if sound.numel() >= n else torch.nn.functional.pad(sound, (0, n - sound.numel()))   # made up or cut at its END
            out[at:at + n] += weight * got
        if out is None:                                          # nothing above NOTHING anywhere: nothing was given to Applio
            return torch.zeros(x.numel()), rate, [], 0.0
        return out, rate_out, lines, _now() - start
    finally:
        shutil.rmtree(work, ignore_errors=True)                  # every program has ended by now: its files can go


def convert_problem(pitch_shift=None, **settings) -> str:
    """'' when the settings can be used, else what is wrong. None: not known yet (a linked input)."""
    for name, value in settings.items():
        if value is not None:
            problem = in_range(name, value, CONVERT_LIMITS, "BFS Voice Convert")
            if problem:
                return problem
    if pitch_shift is not None and pitch_shift not in (SHIFT_TO_VOICE, SHIFT_BY_HAND):
        return f"BFS Voice Convert: pitch_shift must be '{SHIFT_TO_VOICE}' or '{SHIFT_BY_HAND}' (it is '{pitch_shift}')."
    return ""


def semitones_text(n: int) -> str:
    return "not shifted" if n == 0 else f"{abs(n)} semitone{'s' if abs(n) != 1 else ''} {'up' if n > 0 else 'down'}"


class BFSVoiceConvert:
    """Gives speech another voice, through an Applio (RVC) install that runs as a program of its own."""

    @classmethod
    def INPUT_TYPES(cls):
        limit = CONVERT_LIMITS
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "The speech to convert, for example BFS Voice Pick's voice. Where it is silent the result can hold faint noise; BFS Voice Join takes that out again."}),
            "voice": ("STRING", {"default": "", "tooltip": "Name of the trained voice: its folder inside the Applio folder's logs. Empty: the only voice there. With more than one the run stops and lists them."}),
            "voice_file": ("STRING", {"default": "", "tooltip": "Empty: the voice file trained longest (NAME_150e_... before NAME_100e_...). Or one file name from the voice's folder, to hear the voice after fewer epochs."}),
            "pitch_shift": ([SHIFT_TO_VOICE, SHIFT_BY_HAND], {"default": SHIFT_TO_VOICE, "tooltip": "to the new voice: the speech is moved up or down by whole semitones so that its middle pitch lands on the new voice's (new_voice_hz). semitones: moved by the number you set. The melody and the timing of the speech stay either way."}),
            "new_voice_hz": ("FLOAT", {"default": 0.0, "min": limit["new_voice_hz"][0], "max": limit["new_voice_hz"][1], "step": 1.0, "tooltip": "The middle pitch of the new voice in Hz. 0: taken from the pitch files Applio made of the voice's training clips. Used with pitch_shift 'to the new voice'."}),
            "semitones": ("INT", {"default": 0, "min": limit["semitones"][0], "max": limit["semitones"][1], "tooltip": "Semitones up (+) or down (-); 12 is one octave. Used with pitch_shift 'semitones'."}),
            "index_rate": ("FLOAT", {"default": 0.5, "min": limit["index_rate"][0], "max": limit["index_rate"][1], "step": 0.05, "tooltip": "How much the voice's index file is used. Higher: closer to the new voice, but noise in the training clips comes through more. 0: not used, and the index file need not be there."}),
            "protect": ("FLOAT", {"default": 0.33, "min": limit["protect"][0], "max": limit["protect"][1], "step": 0.01, "tooltip": "Keeps consonants and breaths from being changed too much. Lower protects more; 0.5 switches it off."}),
            "max_minutes": ("INT", {"default": 30, "min": limit["max_minutes"][0], "max": limit["max_minutes"][1], "tooltip": "The whole conversion, all pieces of a long sound together, is stopped when it takes longer than this."}),
        }}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    OUTPUT_TOOLTIPS = (
        "The same speech in the new voice: one channel, at the voice's own rate (48000 for a 48 kHz voice), as long as the input.",
        "Which voice file and index were used, the pitch found and the shift, how long it took, and for a long sound into how many pieces it was cut.",
    )
    FUNCTION = "convert"
    CATEGORY = "BFS/voice"
    DESCRIPTION = ("Gives speech another voice with a voice trained in Applio (RVC). Applio must be installed in a folder and Python of its own; "
                   "it is run as a separate program. The melody and timing of the speech stay, its pitch is moved to the new voice's.")

    @classmethod
    def VALIDATE_INPUTS(cls, voice=None, voice_file=None, index_rate=None):
        problem = convert_problem(index_rate=index_rate)
        if problem:
            return problem
        if None in (voice, voice_file, index_rate):
            return True                                          # linked: known only when it runs
        try:
            find_voice(applio_place()[0], voice, voice_file, index_rate)
        except ValueError as e:
            return str(e)
        return True

    @classmethod
    def IS_CHANGED(cls, voice="", voice_file="", index_rate=0.5, **_):
        """The voice file and the index as they are now: a voice trained further under the same name is converted anew."""
        try:
            found = find_voice(applio_place()[0], one(voice), one(voice_file), one(index_rate))
            marks = []
            for path in (found["pth"], found["index"]):
                if path:
                    st = os.stat(path)
                    marks.append(f"{path}:{st.st_size}:{st.st_mtime_ns}")
            return "|".join(marks)
        except Exception:                                        # nothing there, or not known yet: the run itself says so
            return "not found"

    def convert(self, audio, voice, voice_file, pitch_shift, new_voice_hz, semitones, index_rate, protect, max_minutes):
        node = "BFS Voice Convert"
        wave, rate = one_sound(audio, node)
        pitch_shift, new_voice_hz, semitones = one(pitch_shift), one(new_voice_hz), one(semitones)
        index_rate, protect, max_minutes = one(index_rate), one(protect), one(max_minutes)
        problem = convert_problem(pitch_shift, new_voice_hz=new_voice_hz, semitones=semitones, index_rate=index_rate, protect=protect, max_minutes=max_minutes)
        if problem:
            raise ValueError(problem)
        mono = wave.detach().to("cpu", torch.float32).mean(0)
        if not bool(torch.isfinite(mono).all()):
            raise ValueError(f"{node}: the sound holds values that are not numbers (a broken file or a failed separation).")
        if not mono.numel() or float(mono.abs().max()) < NOTHING:
            report = f"{node}: nothing to convert (the sound given is silent: was anything picked?). Applio was not run."
            print(f"[BFSNodes] Voice Convert: {report.split(': ', 1)[1]}")
            return ({**audio, "waveform": torch.zeros(1, 1, mono.numel())}, report)
        folder, place = applio_place()                           # the server's setting: nothing of the workflow chooses the program
        found = find_voice(folder, one(voice), one(voice_file), index_rate)
        if pitch_shift == SHIFT_BY_HAND:
            shift = int(round(semitones))
            pitch_line = f"Pitch: {semitones_text(shift)} (set by hand)."
        else:
            hz = track_pitch(mono, rate)
            hz = hz[hz > 0]
            if new_voice_hz > 0:
                new, where = float(new_voice_hz), "new_voice_hz"
            else:
                new, where = voice_pitch(found["dir"]), "from the voice's training clips"
            if len(hz) * STEP_S < MIN_PITCHED_S:
                shift = 0
                pitch_line = f"Pitch: not shifted, there is too little speech with a pitch to go by (the new voice is around {new:.0f} Hz, {where})."
            else:
                old = float(np.median(hz))
                shift, limited = shift_for(old, new)
                pitch_line = (f"Pitch: the speech is around {old:.0f} Hz, the new voice around {new:.0f} Hz ({where}): {semitones_text(shift)}"
                              + (f" (limited to {MAX_SHIFT}: Applio goes no further)." if limited else "."))
        _free_memory()
        out, rate_out, _, took = convert_voice(mono, rate, found, shift=shift, index_rate=float(index_rate), protect=float(protect),
                                               max_seconds=60.0 * float(max_minutes))
        used = f"index {os.path.basename(found['index'])} (index_rate {index_rate:g})" if found["index"] else "no index (index_rate 0)"
        embedder = f", embedder {found['embedder']}" if found.get("embedder") else ""
        lines = [f"{node}: voice '{found['voice']}', file {os.path.basename(found['pth'])}, {used}{embedder}.",
                 f"Applio in '{found['folder']}' ({place}).", pitch_line]
        pieces = plan_pieces(mono, rate)                         # the same tensor as convert_voice's: the same pieces
        if len(pieces) > 1:
            lines.append(f"Converted {mono.numel() / rate:.1f} s of sound in {len(pieces)} pieces, each in a run of Applio of its own; it took {took:.1f} s.")
        else:
            lines.append(f"Converted {mono.numel() / rate:.1f} s of sound; it took {took:.1f} s.")
        silence = (mono.numel() - sum(b - a for a, b in pieces)) / rate          # also for a long sound that is one piece
        if silence >= 0.05:
            lines.append(f"{silence:.1f} s of silence were not given to Applio and are silent in the result.")
        cuts = [stamp(b / rate) for (_, b), (a, _) in zip(pieces[:-1], pieces[1:]) if a == b]
        if cuts:
            more = f" and {len(cuts) - CUTS_LISTED} more" if len(cuts) > CUTS_LISTED else ""
            lines.append(f"Cut where there was no silence of more than {2 * PIECE_EDGE_S:g} s: at {', '.join(cuts[:CUTS_LISTED])}{more}.")
        report = "\n".join(lines)
        print(f"[BFSNodes] Voice Convert: {os.path.basename(found['pth'])}, {pitch_line[7:]} {took:.1f} s")
        return ({**audio, "waveform": out[None, None], "sample_rate": rate_out}, report)


# ================================================================ BFS Voice Join

JOIN_LIMITS = {"voice_gain_db": (-12.0, 12.0), "background_gain_db": (-60.0, 6.0)}
LEVEL_GAIN_MAX_DB = 20.0        # the new voice is brought to the old one's level by at most this much
FIT_SLACK_S = 0.1               # a sound may be this much off the voice track's length; more is another sound
FULL_SCALE = 1.0
REST_HOLDS_VOICE_DB = -6.0      # rest this loud against the picked voice, where that voice was picked: it is not what this pick left
LEVEL_BLOCK = 1 << 20           # samples looked at at once when a level is worked out over a whole sound


def plain(wave: torch.Tensor, what: str) -> torch.Tensor:
    """[channels, samples] float32 on the CPU, the input left as it is."""
    x = wave.detach().to("cpu", torch.float32)
    x = x[None] if x.dim() == 1 else x.flatten(0, -2) if x.dim() > 2 else x
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"BFS Voice Join: {what} holds values that are not numbers (a broken file or a failed conversion).")
    return x


def onto(wave: torch.Tensor, rate: float, to_rate: float, samples: int, what: str) -> torch.Tensor:
    """[channels, n] at `rate` brought to `to_rate` and to `samples`: made up with silence or cut at the END. More
    than FIT_SLACK_S off stops: it is not the same sound."""
    if rate != to_rate and wave.shape[-1]:
        import torchaudio
        wave = torchaudio.functional.resample(wave, int(round(rate)), int(round(to_rate)))
    n = wave.shape[-1]
    if abs(n - samples) > FIT_SLACK_S * to_rate:
        raise ValueError(f"BFS Voice Join: {what} is {n / to_rate:.2f} s long and rest {samples / to_rate:.2f} s. They are not the same sound.")
    return wave[..., :samples] if n >= samples else torch.nn.functional.pad(wave, (0, samples - n))


def level_where_picked(rest: torch.Tensor, mask: torch.Tensor) -> float:
    """How loud `rest` [channels, samples] is where the mask [samples] is 1, over all its channels; 0.0 when the mask
    is 1 nowhere. BFS Voice Pick's own rest is exactly silent there. Worked out block by block, so that a long sound
    needs no memory for it."""
    total, count = 0.0, 0
    for a in range(0, mask.numel(), LEVEL_BLOCK):
        core = mask[a:a + LEVEL_BLOCK] == 1.0
        n = int(core.sum())
        if n:
            total += float(rest[:, a:a + LEVEL_BLOCK][:, core].double().pow(2).sum())
            count += n * rest.shape[0]
    return math.sqrt(total / count) if count else 0.0


def join_voice(converted: torch.Tensor, rate, pick, rest: torch.Tensor, rest_rate, background=None, background_rate=None, *,
               voice_gain_db: float = 0.0, background_gain_db: float = 0.0) -> tuple[torch.Tensor, str]:
    """The finished sound [channels, samples] at rest's rate, and a report: rest, plus the background, plus the
    converted voice where the voice was picked, at the level of the voice it replaces.

    Outside the picked stretches nothing of `converted` comes through, whatever is in it. No input is changed.
    A `rest` that is about as loud as the picked voice where that voice was picked (another sound was connected, or
    rest was changed a great deal) stops; one that is merely not silent there is named in the report. A wrong sound
    that is silent where the voice was picked cannot be told from the right one."""
    node = "BFS Voice Join"
    for name, value in (("voice_gain_db", voice_gain_db), ("background_gain_db", background_gain_db)):
        problem = in_range(name, value, JOIN_LIMITS, node)
        if problem:
            raise ValueError(problem)
    rest_rate = usable_rate(rest_rate, node)
    base = plain(rest, "rest")
    samples = base.shape[-1]
    if not isinstance(pick, dict) or not all(k in pick for k in ("mask", "sample_rate", "level")):
        raise ValueError(f"{node}: pick must come from BFS Voice Pick's pick output.")
    mask = pick["mask"]
    if float(pick["sample_rate"]) != rest_rate or mask.shape[-1] != samples:
        raise ValueError(f"{node}: pick and rest are not from the same BFS Voice Pick ({mask.shape[-1]} samples at {float(pick['sample_rate']):g} Hz "
                         f"and {samples} samples at {rest_rate:g} Hz).")
    mask = mask.detach().to("cpu", torch.float32)
    on = mask > 0.5
    picked = bool(on.any()) and pick["level"] > 0
    rest_note = ""
    if picked:
        inside = level_where_picked(base, mask)                  # BFS Voice Pick's rest is exactly 0 there
        against = 20.0 * math.log10(inside / float(pick["level"])) if inside > 0 else -math.inf
        if against >= REST_HOLDS_VOICE_DB:
            how = "louder than" if against > 0.5 else "as loud as" if against >= -0.5 else f"only {-against:.0f} dB quieter than"
            raise ValueError(f"{node}: where the voice was picked, rest is {how} that voice, and BFS Voice Pick's rest is silent there. "
                             "So rest is another sound, or it was changed a great deal after BFS Voice Pick. Connect the rest output of the "
                             "BFS Voice Pick that pick comes from, not its voice output and not the vocals of the separation node; "
                             "music or another sound to lay under the result goes into background, not into rest.")
        if inside > SILENT:
            rest_note = (f"rest is not silent where the voice was picked ({-against:.0f} dB quieter than that voice); BFS Voice Pick's rest is "
                         "silent there. If rest was changed after BFS Voice Pick, what the change left is now under the new voice; "
                         "if it is another sound, connect BFS Voice Pick's rest.")
    out = base
    if background is not None:
        back = onto(plain(background, "background"), usable_rate(background_rate, node), rest_rate, samples, "background")
        channels = max(out.shape[0], back.shape[0])
        if out.shape[0] not in (1, channels) or back.shape[0] not in (1, channels):
            raise ValueError(f"{node}: rest has {out.shape[0]} channels and background {back.shape[0]}; they do not go together.")
        out = out.expand(channels, -1) + back.expand(channels, -1) * (10.0 ** (background_gain_db / 20.0))
    notes = []
    if not picked:
        notes.append("Nothing was picked: the sound is rest and background, without a new voice.")
    else:
        new = onto(plain(converted, "converted"), usable_rate(rate, node), rest_rate, samples, "converted").mean(0)
        level = float(new[on].double().pow(2).mean().sqrt())
        if level < SILENT:
            raise ValueError(f"{node}: converted is silent where the voice was picked. Is it BFS Voice Convert's audio of the same BFS Voice Pick?")
        gain_db = 20.0 * math.log10(float(pick["level"]) / level)
        limited = abs(gain_db) > LEVEL_GAIN_MAX_DB
        gain_db = max(-LEVEL_GAIN_MAX_DB, min(LEVEL_GAIN_MAX_DB, gain_db))
        notes.append(f"The new voice was turned {'up' if gain_db >= 0 else 'down'} by {abs(gain_db):.1f} dB to the level of the voice it replaces"
                     + (f" (limited to {LEVEL_GAIN_MAX_DB:g} dB: it came back much {'quieter' if gain_db > 0 else 'louder'} than that)" if limited else "")
                     + (f", then {'up' if voice_gain_db > 0 else 'down'} by {abs(voice_gain_db):g} dB (voice_gain_db)." if voice_gain_db else "."))
        if rest_note:
            notes.append(rest_note)
        out = out + new * mask * (10.0 ** ((gain_db + voice_gain_db) / 20.0))     # the mask again: nothing of the converter outside it
    out = out.clone() if out is base else out.contiguous()
    peak = float(out.abs().max()) if out.numel() else 0.0
    if peak > FULL_SCALE:
        out = out * (FULL_SCALE / peak)                          # all channels alike
        down = 20.0 * math.log10(peak / FULL_SCALE)
        notes.append(f"The whole sound was turned down by {f'{down:.1f}' if down >= 0.05 else 'less than 0.1'} dB to stay under full scale.")
    return out, f"{node}: " + " ".join(notes)


class BFSVoiceJoin:
    """Puts the converted voice back where the old one was, over everything that was left."""

    @classmethod
    def INPUT_TYPES(cls):
        (voice_low, voice_high), (back_low, back_high) = JOIN_LIMITS["voice_gain_db"], JOIN_LIMITS["background_gain_db"]
        return {"required": {
            "converted": ("AUDIO", {"tooltip": "BFS Voice Convert's audio: the picked speech in the new voice."}),
            "pick": ("BFS_VOICE_PICK", {"tooltip": "BFS Voice Pick's pick: where the voice was picked."}),
            "rest": ("AUDIO", {"tooltip": "BFS Voice Pick's rest: everything of the voice track that was not picked."}),
            "voice_gain_db": ("FLOAT", {"default": 0.0, "min": voice_low, "max": voice_high, "step": 0.5, "tooltip": "0: the new voice is as loud as the voice it replaces. Above 0 louder, below quieter."}),
            "background_gain_db": ("FLOAT", {"default": 0.0, "min": back_low, "max": back_high, "step": 0.5, "tooltip": "0: the background is as loud as in the original. Lower it to turn wind or music down; -60 is as good as off."}),
        }, "optional": {
            "background": ("AUDIO", {"tooltip": "The sound without the voices: the instruments of the separation node. Left out: only the voice track is joined."}),
        }}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    OUTPUT_TOOLTIPS = (
        "The finished sound: rest's length and rate. Outside the picked stretches it is the original sound.",
        "By how much the new voice was turned up or down, whether the whole was turned down to stay under full scale, and whether rest held sound where the voice was picked.",
    )
    FUNCTION = "join"
    CATEGORY = "BFS/voice"
    DESCRIPTION = ("Puts the converted voice back where BFS Voice Pick took the old one out, at the old voice's level, over the rest of the voice "
                   "track and the background. Outside the picked stretches the sound stays the original.")

    def join(self, converted, pick, rest, voice_gain_db, background_gain_db, background=None):
        node = "BFS Voice Join"
        rest_wave, rest_rate = one_sound(rest, node)
        new_wave, new_rate = one_sound(converted, node)
        back_wave, back_rate = one_sound(background, node) if background is not None else (None, None)
        out, report = join_voice(new_wave, new_rate, pick, rest_wave, rest_rate, back_wave, back_rate,
                                 voice_gain_db=float(one(voice_gain_db)), background_gain_db=float(one(background_gain_db)))
        print(f"[BFSNodes] Voice Join: {report.split(': ', 1)[1]}")
        return ({**rest, "waveform": out[None], "sample_rate": rest["sample_rate"]}, report)


# ================================================================ BFS Voice Video

VIDEO_CODECS = {".mp4": "aac", ".mov": "aac", ".m4v": "aac", ".mkv": "aac", ".webm": "libopus"}     # the sound's codec, by the video's ending
VIDEO_KINDS = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".mkv": "matroska", ".webm": "matroska"}  # what a file with that ending is inside: it is read as that, never as what it holds
SOUND_ENDINGS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma")     # BFS Voice Files hands these on as well: no picture, nothing to write
FASTSTART = (".mp4", ".mov", ".m4v")
SOUND_BITRATE = "256k"
VIDEO_SLACK_S = 1.0             # the new sound and the video's own may differ in length by this much
VIDEO_LIMIT_S = 30 * 60.0       # writing the video is stopped after this
VIDEOS_LISTED = 20              # videos of the folder named in the message when the one asked for is not there
NEW_VOICE = "_new_voice"


def _comfy_folders() -> tuple[str, str]:
    """(input, output) folders of this ComfyUI."""
    import folder_paths
    return folder_paths.get_input_directory(), folder_paths.get_output_directory()


def say(text: str) -> None:
    """A line for the console. A console that cannot show a letter of it (of a file name, mostly) gets that letter
    written out (\\xe9): a line for the console never stops a run."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "backslashreplace").decode("ascii"))


def _ffmpeg() -> str:
    """The ffmpeg program of the server: the first one in the folders of its PATH, else the one of the imageio-ffmpeg
    package when that is installed; '' when there is none. Nothing of a workflow has a say in it.

    Only folders named in PATH by their full path are looked in: never the folder ComfyUI happens to have been
    started in. On Windows only a program file counts (ffmpeg.exe): a batch file (ffmpeg.bat, ffmpeg.cmd) would be
    run through cmd.exe, and cmd.exe reads signs like & in a folder name as commands. What the package names counts
    only as the full path of a file that is there: a bare or relative name would be looked up in the current folder."""
    windows = os.name == "nt"
    for folder in os.environ.get("PATH", os.defpath).split(os.pathsep):
        folder = folder.strip('"') if windows else folder        # Windows takes an entry in quotes
        path = os.path.join(folder, "ffmpeg.exe" if windows else "ffmpeg")
        if os.path.isabs(folder) and os.path.isfile(path) and (windows or os.access(path, os.X_OK)):
            return path
    try:
        import imageio_ffmpeg
        found = imageio_ffmpeg.get_ffmpeg_exe() or ""
    except Exception:
        return ""
    return found if os.path.isabs(found) and os.path.isfile(found) and (not windows or found.lower().endswith(".exe")) else ""


def file_name(name: str, windows=None) -> bool:
    """A file name and nothing more: no folder in it, nothing that leads elsewhere. On Windows a backslash and a
    colon lead elsewhere too (a folder, a drive, a second stream of a file); on Linux and macOS both are signs of a
    name like any other, and a recording may have them. `windows`: None for the system this runs on."""
    windows = os.name == "nt" if windows is None else windows
    return bool(name) and name not in (".", "..") and not any(c in name for c in ("/\\:" if windows else "/"))


def in_folder(text, base: str) -> str:
    """A name is looked up inside `base`; a full path, or one that starts with ~ (the home folder), is used as it is.
    Always a full path; '' for nothing typed."""
    p = os.path.expanduser(typed(text))
    return os.path.abspath(p if os.path.isabs(p) else os.path.join(base, p)) if p else ""


def stretch(seen: tuple, packet) -> tuple:
    """(the first time stamp, the end of the last packet) of a track so far, with this packet counted in; in the
    track's own count of time. A packet without a time stamp changes nothing."""
    if packet.pts is None:
        return seen
    first, end = seen
    stop = packet.pts + (packet.duration or 0)
    return (packet.pts if first is None else min(first, packet.pts), stop if end is None else max(end, stop))


def video_times(path: str, read_as: str) -> dict:
    """What a video file says about itself: {"picture": it has one, "sound": it has a sound track, "file_start",
    "sound_start" (seconds; when the first sample of its sound track plays; None without a sound track), "seconds"
    (of its sound track; of the file when it has no sound track; None: not known), "left_out": (sound tracks after
    the first, subtitle tracks)}. `read_as`: what the file is inside ('mov' or 'matroska'); it is opened as that and
    as nothing else, so that what a file holds never chooses how it is read. The file is only read.

    "seconds" of a sound track is the track's own length, never the file's: a sound track that starts late, or ends
    before the picture does, is shorter than the file. In an mp4 or mov the track states its length and is believed.
    In an mkv or webm no track states one (a length found there is the file's, or a guess from the file's size), so
    the track is measured: from its first packet to the end of its last, by reading the packets without decoding
    them. A video without a sound track is measured by its picture in the same way."""
    import av
    with av.open(path, format=read_as) as container:
        pictures, sounds = list(container.streams.video), list(container.streams.audio)
        whole = container.duration / 1_000_000 if container.duration else None
        file_start = container.start_time / 1_000_000 if container.start_time is not None else 0.0
        measured = lambda seen, track: float((seen[1] - seen[0]) * track.time_base) if seen[0] is not None and seen[1] > seen[0] else None
        stated = read_as == "mov"                                # only there does a track, or the file, state a length of its own
        sound_start = seconds = None
        if sounds:
            track = sounds[0]
            seconds = float(track.duration * track.time_base) if stated and track.duration else None
            seen, looked = (None, None), False
            for packet in container.demux(track):
                seen = stretch(seen, packet)
                if not looked:
                    for frame in packet.decode():                # the first sample as a decoder hands it on: after what the
                        looked = True                            # codec puts before the sound, which the track's own start counts in
                        if frame.pts is not None:
                            sound_start = float(frame.pts * frame.time_base)
                        break
                if looked and seconds is not None:               # the track states its length: nothing more is read
                    break
            if seconds is None:
                seconds = measured(seen, track)
            if sound_start is None:
                sound_start = float(track.start_time * track.time_base) if track.start_time is not None else file_start
        else:
            seconds = whole if stated else None
            if seconds is None and pictures:
                seen = (None, None)
                for packet in container.demux(pictures[0]):
                    seen = stretch(seen, packet)
                seconds = measured(seen, pictures[0]) or whole
        return {"picture": bool(pictures), "sound": bool(sounds), "file_start": file_start, "sound_start": sound_start, "seconds": seconds,
                "left_out": (max(0, len(sounds) - 1), len(container.streams.subtitles))}


def remux_command(ffmpeg: str, video: str, sound: str, out: str, *, read_as: str, offset: float = 0.0) -> list[str]:
    """The ffmpeg call that writes `out`: every picture of `video` copied as it is (not encoded again), `sound` (a
    WAV) as its only sound track. `read_as`: what `video` is inside ('mov' or 'matroska'); ffmpeg is told, so that
    what a file holds never chooses how it is read. `offset`: seconds after the start of the file at which the sound
    begins (a video whose own sound track starts late). -n: a file that is there is never written over."""
    ending = os.path.splitext(out)[1].lower()
    argv = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-f", read_as, "-i", video]
    if offset > 0:
        argv += ["-itsoffset", f"{offset:.6f}"]
    argv += ["-f", "wav", "-i", sound, "-map", "0:v", "-map", "1:a:0", "-c:v", "copy", "-copyinkf", "-c:a", VIDEO_CODECS[ending], "-b:a", SOUND_BITRATE,
             "-map_metadata", "0"]
    if ending in FASTSTART:
        argv += ["-movflags", "+faststart"]
    return argv + [out]


def claim_name(folder: str, stem: str, ending: str) -> str:
    """Takes a name in `folder` that nothing has: STEM_new_voice.mp4, then STEM_new_voice_2.mp4, and so on. The name
    is taken by making an empty file under it, so that two runs at once never get the same one."""
    n = 0
    while True:
        n += 1
        path = os.path.join(folder, f"{stem}{NEW_VOICE}{'' if n == 1 else f'_{n}'}{ending}")
        if os.path.lexists(path):
            continue
        try:
            with open(path, "xb"):
                return path
        except FileExistsError:                                  # taken between the look and the making: the next one
            continue


def write_video(wave: torch.Tensor, rate, video: str, out_folder: str) -> str:
    """Writes a copy of `video` into `out_folder` with the sound [channels, samples] as its sound track and hands back
    its path. The picture is copied, the source file is only read, and a file that is there is never written over."""
    node = "BFS Voice Video"
    video, out_folder = os.path.abspath(video), os.path.abspath(out_folder)      # full paths: ffmpeg reads neither as an option nor as an address
    name = os.path.basename(video)
    stem, ending = os.path.splitext(name)
    ending = ending.lower()
    x = wave.detach().to("cpu", torch.float32)
    x = x[None] if x.dim() == 1 else x.flatten(0, -2) if x.dim() > 2 else x
    if not x.shape[-1]:
        raise ValueError(f"{node}: the sound is empty.")
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"{node}: the sound holds values that are not numbers (a broken file or a failed conversion).")
    if x.shape[0] > 2:
        x = x.mean(0, keepdim=True)
    read_as = VIDEO_KINDS[ending]
    try:
        times = video_times(video, read_as)
    except Exception as e:
        raise ValueError(f"{node}: '{name}' could not be read as a video ({e}). A file is read as what its ending says: "
                         "if it is another kind of file, give it the ending of what it is.") from None
    if not times["picture"]:
        raise ValueError(f"{node}: '{name}' holds no picture. This node puts a new sound under the picture of a video.")
    seconds = x.shape[-1] / rate
    its = "the video's sound" if times["sound"] else "the video"
    if not times["seconds"]:
        raise ValueError(f"{node}: how long {its} is could not be read from '{name}', so the node cannot tell whether the sound is this "
                         "video's. Nothing was written.")
    if abs(seconds - times["seconds"]) > VIDEO_SLACK_S:
        raise ValueError(f"{node}: the sound is {seconds:.1f} s long and {its} {times['seconds']:.1f} s. It is not this video's sound.")
    offset = (times["sound_start"] - times["file_start"]) if times["sound"] else 0.0
    if offset < 0:                                               # cannot begin before the file does: that much goes from the start
        x, offset = x[:, int(round(-offset * rate)):], 0.0
    ffmpeg = _ffmpeg()
    if not ffmpeg:
        raise ValueError(f"{node}: no ffmpeg was found on this server (looked in the folders of its PATH for the program ffmpeg, on Windows "
                         "ffmpeg.exe, and for the imageio-ffmpeg package). Install ffmpeg.")
    try:
        os.makedirs(out_folder, exist_ok=True)
    except OSError as e:
        raise ValueError(f"{node}: the output folder '{out_folder}' could not be made ({e}).") from None
    part = os.path.join(out_folder, f".bfs_voice_video_{os.urandom(8).hex()}{ending}")     # ffmpeg makes it; renamed when whole:
    if os.path.lexists(part):                                                              # a half-written file never has the final name
        raise ValueError(f"{node}: a file with the name drawn for the unfinished video is already there ('{part}'). It was not touched "
                         "and nothing was written. Queue again.")
    root = _temp_root()
    os.makedirs(root, exist_ok=True)
    work = tempfile.mkdtemp(prefix="bfs_voice_video_", dir=root)
    try:
        sound = os.path.join(work, "new.wav")
        peak = float(x.abs().max()) if x.numel() else 0.0
        if peak > FULL_SCALE:                                    # write_wav16 turns it down; here it is said
            say(f"[BFSNodes] Voice Video: the sound goes above full scale: the whole of it is turned down by "
                f"{20.0 * math.log10(peak / FULL_SCALE):.1f} dB, all channels alike.")
        write_wav16(sound, x, rate)
        try:
            code, lines, took, _ = run_program(remux_command(ffmpeg, video, sound, part, read_as=read_as, offset=offset), work,
                                               dict(os.environ), VIDEO_LIMIT_S, "Voice Video", program="ffmpeg")
        except TookTooLong as e:
            last = "\n".join(e.lines) or "(it printed nothing)"
            raise ValueError(f"{node}: stopped after {VIDEO_LIMIT_S / 60:g} minutes. ffmpeg was ended. Its last lines:\n{last}") from None
        last = "\n".join(lines) or "(it printed nothing)"
        whole = False
        if code == 0 and os.path.isfile(part) and os.path.getsize(part):
            try:
                written = video_times(part, read_as)
                whole = written["picture"] and written["sound"]
            except Exception:
                whole = False
        if not whole:
            raise ValueError(f"{node}: ffmpeg wrote no video (it ended with code {code}). Its last lines:\n{last}")
        final = claim_name(out_folder, stem, ending)
        try:
            os.replace(part, final)                              # over the empty file that holds the name
        except OSError as e:
            try:
                os.remove(final)                                 # the empty file that held the name
            except OSError:
                pass
            raise ValueError(f"{node}: the new video could not be given its name ('{final}': {e}).") from None
        left = [f"{n} {what}{'s' if n != 1 else ''}" for n, what in zip(times["left_out"], ("other sound track", "subtitle track")) if n]
        say(f"[BFSNodes] Voice Video: wrote {final} ({seconds:.1f} s of sound, picture copied, {took:.1f} s)"
            + (f"; not copied: {' and '.join(left)}" if left else ""))
        return final
    finally:
        try:
            if os.path.lexists(part):
                os.remove(part)
        except OSError as e:                                     # held open by another program, say: the error or the cancel that is
            say(f"[BFSNodes] Voice Video: the unfinished file '{part}' could not be removed ({e}). Delete it by hand.")   # on its way stays the one that is seen
        shutil.rmtree(work, ignore_errors=True)


class BFSVoiceVideo:
    """Writes a copy of a video with a new sound. The picture is copied as it is."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "The new sound for the video, for example BFS Voice Join's audio."}),
            "folder": ("STRING", {"default": "voice_in", "tooltip": "The folder the video is in. A name is looked up inside ComfyUI's input folder; a full path, or one that starts with ~ (the home folder), is used as it is. The same folder as in BFS Voice Files."}),
            "name": ("STRING", {"default": "", "tooltip": "The video's file name in that folder. Connect BFS Voice Files' name. A sound file handed on by BFS Voice Files is passed by: nothing is written for it."}),
            "output_folder": ("STRING", {"default": "voice_convert", "tooltip": "Where the new video is written, as NAME_new_voice with the video's ending. A name is created inside ComfyUI's output folder; a full path, or one that starts with ~ (the home folder), is used as it is. A file that is already there is never replaced: the new one gets a number."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_TOOLTIPS = ("The path of the video that was written; empty when the name was a sound file's.",)
    OUTPUT_NODE = True
    FUNCTION = "write"
    CATEGORY = "BFS/voice"
    DESCRIPTION = ("Writes a copy of a video with a new sound, for example BFS Voice Join's. The picture is copied as it is, not encoded again; "
                   "the video file itself is only read.")

    def write(self, audio, folder, name, output_folder):
        node = "BFS Voice Video"
        wave, rate = one_sound(audio, node)
        input_dir, output_dir = _comfy_folders()
        source = in_folder(one(folder), input_dir)
        name = typed(one(name))
        out_folder = in_folder(one(output_folder), output_dir)
        if not name:
            raise ValueError(f"{node}: name is empty. Connect BFS Voice Files' name, or type the video's file name.")
        if not file_name(name):
            raise ValueError(f"{node}: name ('{name}') must be a plain file name, without a folder" + (" and without a colon" if os.name == "nt" else "")
                             + "; the folder goes into folder.")
        ending = os.path.splitext(name)[1].lower()
        if ending in SOUND_ENDINGS:                              # BFS Voice Files reads sound files too: the run goes on for the videos
            say(f"[BFSNodes] Voice Video: '{name}' is a sound file: there is no picture to put the new sound under. Nothing was written.")
            return {"ui": {"images": [], "animated": (False,)}, "result": ("",)}
        if ending not in VIDEO_CODECS:
            raise ValueError(f"{node}: '{name}' is not a video this node can write (it writes {', '.join(e[1:] for e in VIDEO_CODECS)}).")
        if not source or not os.path.isdir(source):
            raise ValueError(f"{node}: the folder '{source or one(folder)}' does not exist.")
        if not out_folder:
            raise ValueError(f"{node}: output_folder is empty.")
        if os.path.normcase(os.path.realpath(out_folder)) == os.path.normcase(os.path.realpath(source)):
            raise ValueError(f"{node}: output_folder is the folder the video is in ('{source}'). The new video would be read as one more "
                             "recording the next time. Choose another folder.")
        video = os.path.join(source, name)
        if not os.path.isfile(video):
            there = sorted(n for n in os.listdir(source) if os.path.splitext(n)[1].lower() in VIDEO_CODECS and os.path.isfile(os.path.join(source, n)))
            more = f" and {len(there) - VIDEOS_LISTED} more" if len(there) > VIDEOS_LISTED else ""
            raise ValueError(f"{node}: '{name}' is not in '{source}'. There: {', '.join(there[:VIDEOS_LISTED]) or 'no video'}{more}.")
        final = write_video(wave, rate, video, out_folder)
        shown = []
        try:
            inside = os.path.commonpath([os.path.abspath(output_dir), os.path.abspath(final)]) == os.path.abspath(output_dir)
        except ValueError:                                       # another drive
            inside = False
        if inside:                                               # ComfyUI can show only what is in its output folder
            sub = os.path.relpath(os.path.dirname(final), os.path.abspath(output_dir))
            shown = [{"filename": os.path.basename(final), "subfolder": "" if sub == "." else sub.replace(os.sep, "/"), "type": "output"}]
        # ComfyUI joins the answers of a node that ran once per list item key by key, by the keys of the first one:
        # every answer has the same two keys, whatever it shows
        return {"ui": {"images": shown, "animated": (bool(shown),)}, "result": (final,)}


NODE_CLASS_MAPPINGS = {"BFSVoicePick": BFSVoicePick, "BFSVoiceConvert": BFSVoiceConvert, "BFSVoiceJoin": BFSVoiceJoin, "BFSVoiceVideo": BFSVoiceVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"BFSVoicePick": "BFS Voice Pick", "BFSVoiceConvert": "BFS Voice Convert", "BFSVoiceJoin": "BFS Voice Join",
                              "BFSVoiceVideo": "BFS Voice Video"}
