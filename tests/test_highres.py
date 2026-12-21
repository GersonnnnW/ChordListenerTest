"""High-accuracy mode: large note detectors specialised for one instrument."""

import numpy as np
import pytest

from chordlistener import Analysis, AnalysisOptions, analyze, highres
from tools.evaluate import note_f1

needs_model = pytest.mark.skipif(not highres.available("piano"), reason="piano model not installed")


def test_resample_keeps_a_tone_in_tune():
    t = np.arange(22050) / 22050
    out = highres.resample(np.sin(2 * np.pi * 440 * t).astype(np.float32))
    assert len(out) == 16000
    peak = np.argmax(np.abs(np.fft.rfft(out)))
    assert abs(peak - 440) <= 1  # 1 Hz bins over one second


def _outputs(frames, notes):
    out = {k: np.zeros((frames, 88), np.float32) for k in ("frame", "onset", "offset", "velocity")}
    for start, end, key in notes:
        out["frame"][start:end, key] = 0.9
        out["onset"][start - 3 : start + 4, key] = [0.1, 0.3, 0.6, 0.9, 0.6, 0.3, 0.1]
        out["velocity"][start, key] = 0.7
    return out


def test_decode_reads_attacks_and_releases():
    notes = highres.decode(_outputs(400, [(50, 120, 39), (60, 200, 43), (150, 300, 39)]))
    got = [(round(n.start, 2), round(n.end, 2), n.pitch) for n in notes]
    assert got == [(0.5, 1.2, 60), (0.6, 2.0, 64), (1.5, 3.0, 60)]
    assert all(0 < n.confidence < 1 and n.velocity == pytest.approx(0.7) for n in notes)


def test_a_repeated_key_ends_the_note_before_it():
    notes = highres.decode(_outputs(300, [(50, 250, 40), (100, 250, 40)]))
    assert [(round(n.start, 2), round(n.end, 2)) for n in notes] == [(0.5, 0.99), (1.0, 2.5)]


def test_agreement_between_the_detectors():
    from chordlistener.pitch import Note

    standard = [Note(1.0, 1.5, 60, 0.8, 0.9), Note(2.0, 2.5, 64, 0.8, 0.9), Note(3.0, 3.5, 67, 0.8, 0.2)]
    assert highres.agreement(standard, [Note(1.05, 1.5, 60, 0.7, 0.9), Note(2.0, 2.4, 65, 0.7, 0.9)]) == 0.5
    assert highres.agreement(standard, []) == 0.0
    assert highres.agreement([], standard) == 0.0


def test_silence_has_no_notes():
    assert highres.decode(_outputs(300, [])) == []
    assert highres.decode(_outputs(5, [])) == []


@needs_model
def test_high_accuracy_analysis(song, wav_path, analysis):
    options = AnalysisOptions(accuracy="high")  # the earlier name for piano
    assert options.accuracy == "piano"
    keys = {AnalysisOptions(accuracy=a).cache_key() for a in ("standard", "piano", "guitar")}
    assert len(keys) == 3
    high = analyze(wav_path, options)
    assert high.accuracy == "piano" and analysis.accuracy == "standard" and analysis.note_detector == "standard"
    assert high.note_detector in ("piano", "standard")
    assert note_f1(song, high) > 0.6
    # Beats and chords still come from the standard model.
    assert [c.chord.symbol(high.key) for c in high.chords[:4] if c.chord] == ["C", "G", "Am", "F"]
    again = Analysis.from_record(high.to_record())
    assert again.accuracy == "piano" and again.note_detector == high.note_detector and len(again.notes) == len(high.notes)
    assert high.to_dict()["accuracy"] == "piano" and high.to_dict()["note_detector"] == high.note_detector


@needs_model
def test_piano_recordings_use_the_piano_model(monkeypatch, wav_path):
    # Whatever this recording is, with full agreement required the standard notes are kept, and with none the piano model's.
    monkeypatch.setitem(highres.AGREEMENT, "piano", 1.01)
    assert analyze(wav_path, AnalysisOptions(accuracy="piano")).note_detector == "standard"
    monkeypatch.setitem(highres.AGREEMENT, "piano", 0.0)
    assert analyze(wav_path, AnalysisOptions(accuracy="piano")).note_detector == "piano"


def test_old_records_read_as_piano():
    record = Analysis.from_record({**_minimal_record(), "accuracy": ["high", "piano"]})
    assert record.accuracy == "piano" and record.note_detector == "piano"
    assert Analysis.from_record(_minimal_record()).accuracy == "standard"


def _minimal_record():
    return {"duration": 1.0, "key": [0, False, 0.5], "beats": [0.0, 0.5], "per_bar": 4, "first_downbeat": 0, "chords": [], "notes": []}


def test_guitar_notes_are_combined_with_the_standard_ones():
    from chordlistener.pitch import Note

    standard = [Note(1.0, 1.5, 60, 0.8, 0.95), Note(2.0, 2.5, 64, 0.8, 0.5), Note(3.0, 3.5, 67, 0.8, 0.5)]
    found = [Note(2.03, 2.5, 64, 0.7, 0.4), Note(4.0, 4.5, 71, 0.7, 0.9), Note(5.0, 5.5, 72, 0.7, 0.3)]
    kept = highres.combine(standard, found, keep=0.7, add=0.7)
    # Sure standard note kept; unsure one kept because the guitar model heard it; unsure unheard one dropped;
    # a note only the guitar model heard is added when it is sure, not when it is unsure.
    assert [(n.start, n.pitch) for n in kept] == [(1.0, 60), (2.0, 64), (4.0, 71)]


def test_merge_keeps_the_standard_notes_when_the_music_is_not_that_instrument():
    from chordlistener.pitch import Note

    standard = [Note(float(i), i + 0.5, 60 + i, 0.8, 0.9) for i in range(4)]
    assert highres.merge("piano", standard, []) is None
    assert highres.merge("guitar", standard, []) is None
    assert highres.merge("piano", standard, standard) == standard


@pytest.mark.skipif(not highres.available("guitar"), reason="guitar model not installed")
def test_guitar_mode(wav_path):
    result = analyze(wav_path, AnalysisOptions(accuracy="guitar"))
    assert result.accuracy == "guitar" and result.note_detector in ("guitar", "standard")
    assert result.notes and "guitar_model_ms" in result.timings


def test_piano_in_parts_is_judged_section_by_section():
    from chordlistener.pitch import Note

    # 30 s where both detectors agree (piano), then 30 s where they do not.
    standard = [Note(t * 0.5, t * 0.5 + 0.4, 60 + t % 12, 0.8, 0.9) for t in range(120)]
    found = [Note(n.start, n.end, n.pitch, 0.7, 0.9) for n in standard[:60]] + [Note(30 + k, 30.5 + k, 40, 0.7, 0.9) for k in range(30)]
    merged = highres.merge("piano", standard, found)
    assert merged is not None
    early = [n for n in merged if n.start < 20]
    late = [n for n in merged if n.start >= 40]
    assert all(n.velocity == 0.7 for n in early)  # the piano part: the piano model's notes
    assert all(n.velocity == 0.8 for n in late)  # the rest: the standard notes
    assert highres.merge("piano", standard, []) is None


def _tone_song(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * 22050)) / 22050
    x = np.zeros_like(t, dtype=np.float32)
    for k in range(int(seconds * 2)):
        local = t - k * 0.5
        f = 440 * 2 ** ((60 + (k * 5) % 24 - 69) / 12)
        on = (local >= 0) & (local < 0.5)
        x[on] += (np.exp(-4 * local[on]) * sum(np.sin(2 * np.pi * f * h * local[on]) / h for h in (1, 2, 3))).astype(np.float32)
    return 0.4 * x


def test_resampling_is_quick_and_exact_for_any_length():
    for n in (22050, 100003, 65537):  # two of them primes
        t = np.arange(n) / 22050
        out = highres.resample(np.sin(2 * np.pi * 440 * t).astype(np.float32))
        assert len(out) == round(n * 16000 / 22050)
        middle = slice(1000, len(out) - 1000)
        assert np.abs(out[middle] - np.sin(2 * np.pi * 440 * np.arange(len(out)) / 16000)[middle]).max() < 0.01
    assert [highres._quick_length(n) for n in (1, 7, 11, 97, 128, 1025)] == [1, 8, 12, 100, 128, 1080]


@pytest.mark.parametrize("instrument", highres.INSTRUMENTS)
def test_quick_model_matches_the_full_one(instrument, monkeypatch):
    """Fails when a full model was replaced without running tools/quantize_models.py again."""
    samples = _tone_song(6)
    outputs = []
    for fast in ("0", "1"):
        monkeypatch.setattr(highres, "FAST_MODELS", fast)
        monkeypatch.setattr(highres, "_sessions", {})
        assert highres._wants_fast(instrument) == (fast == "1")
        outputs.append(highres.run_model(samples, instrument))
    full, quick = outputs
    assert full["onset"].max() > 0.3
    for name in ("onset", "frame"):
        assert np.abs(full[name] - quick[name]).mean() < 0.005
        assert np.corrcoef(full[name].ravel(), quick[name].ravel())[0, 1] > 0.97


def test_long_recordings_read_the_same_across_windows(monkeypatch):
    samples = _tone_song(26)
    whole = highres.run_model(samples, "piano")["onset"]
    monkeypatch.setattr(highres, "_SEGMENT", 1000)
    pieces = highres.run_model(samples, "piano")["onset"]
    assert whole.shape == pieces.shape
    assert np.corrcoef(whole.ravel(), pieces.ravel())[0, 1] > 0.95


def test_quick_model_falls_back_to_the_full_one(monkeypatch, tmp_path):
    broken = tmp_path / "piano.fast.onnx"
    broken.write_bytes(b"not a model")
    real = highres.model_path
    monkeypatch.setattr(highres, "model_path", lambda i, fast: str(broken) if fast else real(i, False))
    monkeypatch.setattr(highres, "FAST_MODELS", "1")
    monkeypatch.setattr(highres, "_sessions", {})
    assert highres.run_model(_tone_song(1), "piano")["frame"].shape[1] == 88
