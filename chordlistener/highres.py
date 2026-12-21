"""High-accuracy mode: large note detectors specialised for one instrument.

Each is a high-resolution transcription network in the design of Kong et al.
(ByteDance, 2021; about 20 million parameters), run through ONNX Runtime:

  piano   ByteDance's model, trained on concert piano recordings
  guitar  Xavier Riley's guitar adaptation of it (Queen Mary University of London)

They are about a thousand times larger than Basic Pitch and make an analysis
about six to nine times slower, and each knows only its instrument; but on that
instrument they find far more of the notes, with exact attack and release times.

The model files (models/piano.onnx, models/guitar.onnx) are conversions of the
published checkpoints made with tools/transcriber_export.py. The decoding of
their outputs below follows piano_transcription_inference (Copyright 2020
Qiuqiang Kong, MIT licence), re-implemented with numpy so it runs in
milliseconds. Licences and credits: models/NOTICE-*.txt.
"""

from __future__ import annotations

import logging
import math
import os
import threading

import numpy as np

from .audio import SAMPLE_RATE
from .parallel import in_blocks
from .pitch import Note

RATE = 16000
HOP = 160
FPS = RATE / HOP  # 100 frames a second
N_FFT = 2048
MIDI_OFFSET = 21
# Frames per window, and how many at each end are left to the neighbouring window
# (the network lacks context there). Trained on 10 s, it reads 20 s as
# well, and long windows waste little on the overlap (30 s needs more memory).
_SEGMENT = 2000
_MARGIN = 100
_BATCH = 2
_SHORTEST = 1000

ONSET_THRESHOLD = 0.3
OFFSET_THRESHOLD = 0.3
FRAME_THRESHOLD = 0.1
_MAX_FRAMES = 600  # a held note is cut after six seconds

INSTRUMENTS = ("piano", "guitar")
_MODELS = {
    name: os.environ.get(f"CL_{name.upper()}_MODEL") or os.path.join(os.path.dirname(__file__), "models", f"{name}.onnx")
    for name in INSTRUMENTS
}
# The quick models do most of their arithmetic in 8 bits: the same accuracy,
# about 1.6 times faster on processors with instructions for it (VNNI: Intel
# and AMD servers since about 2019-2022). auto = use them there; CL_FAST_MODELS=1/0 decides by hand.
FAST_MODELS = os.environ.get("CL_FAST_MODELS", "auto")
_sessions: dict = {}
_lock = threading.Lock()


def available(instrument: str = "piano") -> bool:
    return instrument in _MODELS and os.path.exists(_MODELS[instrument])


def installed() -> list[str]:
    """The instruments whose model is present."""
    return [name for name in INSTRUMENTS if available(name)]


def model_path(instrument: str, fast: bool) -> str:
    path = _MODELS[instrument]
    return path[: -len(".onnx")] + ".fast.onnx" if fast else path


def _wants_fast(instrument: str) -> bool:
    if FAST_MODELS == "0" or os.environ.get(f"CL_{instrument.upper()}_MODEL") or not os.path.exists(model_path(instrument, True)):
        return False
    if FAST_MODELS == "1":
        return True
    try:
        with open("/proc/cpuinfo") as fh:
            return any(line.startswith("flags") and "vnni" in line for line in fh)
    except OSError:
        return False  # not Linux: unknown, so the full model


def _get_session(instrument: str):
    if instrument not in _sessions:
        with _lock:
            if instrument not in _sessions:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                threads = int(os.environ.get("CL_MODEL_THREADS", "0"))
                if threads > 0:
                    opts.intra_op_num_threads = threads
                opts.log_severity_level = 3
                providers = ["CPUExecutionProvider"]
                session = None
                if _wants_fast(instrument):
                    try:
                        session = ort.InferenceSession(model_path(instrument, True), opts, providers=providers)
                    except Exception:  # ONNX Runtime raises its own unrelated classes
                        logging.getLogger(__name__).warning("The quick %s model did not load; using the full one", instrument, exc_info=True)
                _sessions[instrument] = session or ort.InferenceSession(model_path(instrument, False), opts, providers=providers)
    return _sessions[instrument]


def resample(samples: np.ndarray, src: int = SAMPLE_RATE, dst: int = RATE) -> np.ndarray:
    """Band-limited resampling by trimming the spectrum (an ideal low-pass)."""
    n = len(samples)
    if n == 0 or src == dst:
        return samples.astype(np.float32, copy=False)
    common = math.gcd(src, dst)
    up, down = dst // common, src // common
    # Pad with silence to a length whose transform is quick (only small prime
    # factors) and that maps to a whole number of samples at the new rate. An
    # unlucky length takes twenty times as long.
    blocks = _quick_length(-(-n // down))
    m = blocks * up
    spectrum = np.fft.rfft(samples.astype(np.float32, copy=False), blocks * down)
    keep = min(len(spectrum), m // 2 + 1)
    out = np.fft.irfft(spectrum[:keep], m) * (up / down)
    return out[: int(round(n * dst / src))].astype(np.float32)


def _quick_length(n: int) -> int:
    """The smallest number from n up with no prime factor above 5."""
    best = 1 << max(0, n - 1).bit_length()
    five = 1
    while five < best:
        three = five
        while three < best:
            best = min(best, three << max(0, -(-n // three) - 1).bit_length())
            three *= 3
        five *= 5
    return best


_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # periodic Hann


def _frames(audio: np.ndarray) -> np.ndarray:
    """Overlapping analysis frames (a view, no copy): centred on every hop, edges reflected."""
    pad = N_FFT // 2
    if len(audio) <= pad:
        audio = np.concatenate([audio, np.zeros(pad + 1 - len(audio), dtype=np.float32)])
    padded = np.pad(audio, pad, mode="reflect")
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    return np.lib.stride_tricks.as_strided(padded, (n_frames, N_FFT), (padded.strides[0] * HOP, padded.strides[0]), writeable=False)


def _power(frames: np.ndarray, start: int, count: int) -> np.ndarray:
    """(count, 1025) power spectrum of frames start.., silent past the end."""
    out = np.zeros((count, N_FFT // 2 + 1), dtype=np.float32)
    have = max(0, min(count, len(frames) - start))
    if have:

        def block(i: int, j: int) -> None:
            spec = np.fft.rfft(frames[start + i : start + j] * _WINDOW, axis=1)
            out[i:j] = spec.real**2 + spec.imag**2

        in_blocks(block, have, 256)
    return out


def run_model(samples: np.ndarray, instrument: str = "piano") -> dict[str, np.ndarray]:
    """The model's four (frames, 88) outputs at 100 frames a second, for 22.05 kHz audio."""
    frames = _frames(resample(samples))
    total = len(frames)
    segment = min(_SEGMENT, max(total, _SHORTEST))  # no silence to chew through on short recordings
    step = segment - 2 * _MARGIN
    n_windows = 1 + max(0, -(-(total - segment) // step))
    session = _get_session(instrument)
    names = ["frame", "onset", "offset", "velocity"]
    out = {k: np.zeros(((n_windows - 1) * step + segment, 88), np.float32) for k in names}
    # Spectra are made window by window, so memory stays flat however long the song.
    for first in range(0, n_windows, _BATCH):
        idx = list(range(first, min(first + _BATCH, n_windows)))
        results = session.run(names, {"power": np.stack([_power(frames, i * step, segment) for i in idx])})
        for k, res in zip(names, results):
            for j, i in enumerate(idx):
                lo = 0 if i == 0 else _MARGIN
                hi = segment if i == n_windows - 1 else segment - _MARGIN
                out[k][i * step + lo : i * step + hi] = res[j, lo:hi]
    return {k: v[:total] for k, v in out.items()}


def _peaks(reg: np.ndarray, threshold: float, neighbour: int) -> tuple[np.ndarray, np.ndarray]:
    """Frames where a regression curve tops out, and the sub-frame shift of that peak."""
    n = len(reg)
    hit = np.zeros(reg.shape, dtype=bool)
    shift = np.zeros(reg.shape, dtype=np.float32)
    if n <= 2 * neighbour:
        return hit, shift
    mid = slice(neighbour, n - neighbour)
    ok = reg[mid] > threshold
    d = np.diff(reg, axis=0)  # d[i] = reg[i+1] - reg[i]
    for i in range(neighbour):
        ok &= d[neighbour - i - 1 : n - neighbour - i - 1] >= 0  # rising into the peak
        ok &= d[neighbour + i : n - neighbour + i] <= 0  # falling after it
    hit[mid] = ok
    t, f = np.nonzero(hit)
    if len(t):
        x0, x1, x2 = reg[t - 1, f], reg[t, f], reg[t + 1, f]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(x0 > x2, (x2 - x0) / (x1 - x2), (x2 - x0) / (x1 - x0)) / 2
        shift[t, f] = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    return hit, shift


def _next_true(mask: np.ndarray) -> np.ndarray:
    """For every frame, the first frame at or after it where `mask` holds (len(mask) if none)."""
    n = len(mask)
    idx = np.where(mask, np.arange(n)[:, None], n)
    return np.minimum.accumulate(idx[::-1], axis=0)[::-1]


def decode(out: dict[str, np.ndarray]) -> list[Note]:
    """Notes from the model's outputs: each onset peak runs until its release."""
    frame, velocity, onset_reg = out["frame"], out["velocity"], out["onset"]
    n = len(frame)
    if n < 10:
        return []
    onset, onset_shift = _peaks(onset_reg, ONSET_THRESHOLD, 2)
    offset, offset_shift = _peaks(out["offset"], OFFSET_THRESHOLD, 4)
    gone = _next_true(frame <= FRAME_THRESHOLD)
    next_offset = _next_true(offset)
    next_onset = _next_true(onset)
    notes: list[Note] = []
    for bgn, f in zip(*np.nonzero(onset)):
        if bgn == 0 or bgn + 1 >= n:
            continue
        limit = min(bgn + _MAX_FRAMES, n - 1)
        again = next_onset[bgn + 1, f]
        fade = gone[bgn + 1, f]
        if again <= fade and again <= limit:
            fin, fin_shift = again - 1, 0.0  # struck again before it faded
        elif fade <= limit:
            off = next_offset[bgn + 1, f]
            fin = off if off <= fade and off - bgn > fade - off else fade
            fin_shift = float(offset_shift[fin, f])
        else:
            fin, fin_shift = limit, float(offset_shift[limit, f])
        start = (bgn + float(onset_shift[bgn, f])) / FPS
        end = (fin + fin_shift) / FPS
        if end - start < 0.03:
            continue
        sure = float(min(0.99, onset_reg[bgn, f]))
        notes.append(Note(start, end, int(f) + MIDI_OFFSET, float(min(1.0, velocity[bgn, f])), sure))
    notes.sort(key=lambda x: (x.start, x.pitch))
    return notes


# Share of the standard detector's confident notes a specialist must also find
# before its notes are used at all.
#   piano   On real piano recordings the two agree on 81-97% of notes; on guitar,
#           voice and band songs mostly far less, and there the piano model misses
#           or invents notes. 0.85 keeps those exactly as good as standard mode
#           while real piano gains almost all of the improvement.
#   guitar  Below 0.5 the guitar model plainly is not hearing a guitar.
AGREEMENT = {"piano": 0.85, "guitar": 0.5}

# The piano model's notes replace the standard ones outright. The guitar model
# is no better than the standard notes on its own (they make different
# mistakes), so the two are combined instead: a standard note the filter was
# unsure of (confidence below KEEP) stays only if the guitar model heard it too,
# and a note only the guitar model heard is added when it is sure (from ADD).
_COMBINE = {"guitar": (0.8, 0.6)}  # instrument: (KEEP, ADD); chosen on GuitarSet player 03 for the fine-tuned model
_SAME_NOTE = 0.08  # seconds between two detections of one note


def agreement(standard: list[Note], found: list[Note]) -> float:
    """How many of the standard detector's confident notes a specialist found too (same key, within 0.1 s)."""
    sure = [n for n in standard if n.confidence >= 0.5]
    if not sure:
        return 0.0
    by_key: dict[int, list[float]] = {}
    for n in found:
        by_key.setdefault(n.pitch, []).append(n.start)
    starts = {k: np.array(sorted(v)) for k, v in by_key.items()}
    hit = 0
    for n in sure:
        times = starts.get(n.pitch)
        if times is None:
            continue
        i = np.searchsorted(times, n.start)
        near = [abs(times[j] - n.start) for j in (i - 1, i) if 0 <= j < len(times)]
        hit += bool(near) and min(near) < 0.1
    return hit / len(sure)


def _starts_by_key(notes: list[Note]) -> dict[int, np.ndarray]:
    by_key: dict[int, list[float]] = {}
    for n in notes:
        by_key.setdefault(n.pitch, []).append(n.start)
    return {k: np.array(sorted(v)) for k, v in by_key.items()}


def _heard(starts: dict[int, np.ndarray], note: Note) -> bool:
    times = starts.get(note.pitch)
    if times is None:
        return False
    i = np.searchsorted(times, note.start)
    return any(abs(times[j] - note.start) < _SAME_NOTE for j in (i - 1, i) if 0 <= j < len(times))


def combine(standard: list[Note], found: list[Note], keep: float, add: float) -> list[Note]:
    """The standard notes checked against a specialist's, plus the ones only it is sure of."""
    theirs, ours = _starts_by_key(found), _starts_by_key(standard)
    notes = [n for n in standard if n.confidence >= keep or _heard(theirs, n)]
    notes += [n for n in found if n.confidence >= add and not _heard(ours, n)]
    return sorted(notes, key=lambda n: (n.start, n.pitch))


SECTION = 20.0  # seconds: a song that is the instrument only in parts is judged section by section
SECTION_NOTES = 10  # sure standard notes a section needs before it is judged on its own


def merge(instrument: str, standard: list[Note], found: list[Note]) -> list[Note] | None:
    """The notes to write in high-accuracy mode, or None when the music is not this instrument anywhere."""
    if instrument in _COMBINE:
        if agreement(standard, found) < AGREEMENT[instrument]:
            return None
        return combine(standard, found, *_COMBINE[instrument])
    if agreement(standard, found) >= AGREEMENT[instrument]:
        return found
    # Not the instrument throughout: perhaps in parts (a piano intro, a solo piano verse).
    # Each section where the two detectors agree well takes the specialist's notes.
    end = max([n.end for n in standard] + [n.end for n in found] + [0.0])
    notes: list[Note] = []
    used = False
    for start in np.arange(0.0, end + SECTION, SECTION):
        ours = [n for n in standard if start <= n.start < start + SECTION]
        theirs = [n for n in found if start <= n.start < start + SECTION]
        sure = sum(1 for n in ours if n.confidence >= 0.5)
        if sure >= SECTION_NOTES and agreement(ours, theirs) >= AGREEMENT[instrument]:
            notes += theirs
            used = True
        else:
            notes += ours
    return sorted(notes, key=lambda n: (n.start, n.pitch)) if used else None


def transcribe(samples: np.ndarray, instrument: str = "piano") -> list[Note]:
    """Notes played in mono 22.05 kHz audio, by the instrument's specialist model."""
    return decode(run_model(samples, instrument))
