"""Unit and integration tests for the AI Music Generation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from music21 import chord, converter, note, stream

from src.generate import (
    export_midi_to_wav,
    sample_with_temperature,
    token_to_element,
    tokens_to_midi,
)
from src.model import build_lstm_model
from src.preprocess import (
    build_training_windows,
    element_to_token,
    parse_midi_files,
    quantize_duration,
    transpose_score_to_canonical_key,
)
from src.train import plot_loss_curves


def test_element_to_token_note_chord_rest() -> None:
    n = note.Note("C4", quarterLength=0.5)
    c = chord.Chord(["E4", "G4", "B4"], quarterLength=1.0)
    r = note.Rest(quarterLength=0.25)

    assert element_to_token(n, include_duration=True) == "C4|0.5"
    assert element_to_token(n, include_duration=False) == "C4"
    assert element_to_token(c, include_duration=True) == "4.7.11|1"
    assert element_to_token(c, include_duration=False) == "4.7.11"
    assert element_to_token(r, include_duration=True, include_rests=True) == "REST|0.25"
    assert element_to_token(r, include_duration=True, include_rests=False) is None


def test_quantize_duration_bounds() -> None:
    assert quantize_duration(0.0, step=0.25) == 0.25
    assert quantize_duration(0.37, step=0.25) == 0.25
    assert quantize_duration(0.38, step=0.25) == 0.5
    assert quantize_duration(10.0, step=0.25, max_duration=4.0) == 4.0


def test_build_training_windows_shapes() -> None:
    seqs = [["C4|0.5", "D4|0.5", "E4|0.5", "F4|0.5", "G4|0.5", "A4|0.5"]]
    vocab = sorted(set(seqs[0]))

    X_emb, y_emb = build_training_windows(seqs, vocab, sequence_length=3, use_embedding=True)
    assert X_emb.shape == (3, 3)
    assert X_emb.dtype == np.int32
    assert y_emb.shape == (3, len(vocab))
    assert np.allclose(y_emb.sum(axis=1), 1.0)

    X_raw, y_raw = build_training_windows(seqs, vocab, sequence_length=3, use_embedding=False)
    assert X_raw.shape == (3, 3, 1)
    assert X_raw.dtype == np.float32
    assert np.all((X_raw >= 0.0) & (X_raw < 1.0))
    assert y_raw.shape == (3, len(vocab))


def test_build_lstm_model_variants() -> None:
    emb_model = build_lstm_model(
        n_vocab=24,
        sequence_length=20,
        use_embedding=True,
        embedding_dim=16,
        lstm_units=(16, 32, 16),
        dense_units=16,
        optimizer_name="adam",
    )
    assert emb_model.input_shape == (None, 20)
    assert emb_model.output_shape == (None, 24)

    raw_model = build_lstm_model(
        n_vocab=24,
        sequence_length=20,
        use_embedding=False,
        lstm_units=(16, 32, 16),
        dense_units=16,
        optimizer_name="rmsprop",
    )
    assert raw_model.input_shape == (None, 20, 1)
    assert raw_model.output_shape == (None, 24)

    with pytest.raises(ValueError):
        build_lstm_model(n_vocab=10, optimizer_name="sgd")


def test_sample_with_temperature_behavior() -> None:
    probs = np.array([0.05, 0.70, 0.25], dtype=np.float64)
    rng = np.random.default_rng(123)

    low_samples = [sample_with_temperature(probs, temperature=0.05, rng=rng) for _ in range(40)]
    assert low_samples.count(1) == 40

    high_samples = [sample_with_temperature(probs, temperature=1.8, rng=rng) for _ in range(100)]
    assert len(set(high_samples)) > 1

    with pytest.raises(ValueError):
        sample_with_temperature(probs, temperature=0.0)


def test_token_roundtrip_and_midi_wav_export(tmp_path: Path) -> None:
    tokens = ["C4|0.5", "4.7.11|1", "REST|0.25", "G4|0.5", "E4|0.5"]
    midi_path = tmp_path / "test_out.mid"
    wav_path = tmp_path / "test_out.wav"

    tokens_to_midi(tokens, midi_path, use_token_duration=True)
    assert midi_path.exists() and midi_path.stat().st_size > 0

    parsed = converter.parse(str(midi_path))
    assert len(list(parsed.flatten().notes)) >= 3

    # Verify raw parse_midi_files also reads it cleanly
    seqs = parse_midi_files(tmp_path, include_duration=True, include_rests=True)
    assert len(seqs) == 1 and len(seqs[0]) >= 3

    export_midi_to_wav(midi_path, wav_path, sample_rate=22050)
    assert wav_path.exists() and wav_path.stat().st_size > 100

    # Verify token_to_element handles chords in middle octave
    chord_elem = token_to_element("4.7.11|0.5")
    assert isinstance(chord_elem, chord.Chord)
    assert all(p.octave == 4 for p in chord_elem.pitches)


def test_plot_loss_curves(tmp_path: Path) -> None:
    plot_path = tmp_path / "loss.png"
    history = {
        "loss": [2.1, 1.7, 1.3],
        "val_loss": [2.2, 1.8, 1.5],
        "accuracy": [0.2, 0.35, 0.5],
        "val_accuracy": [0.18, 0.32, 0.45],
    }
    plot_loss_curves(history, plot_path)
    assert plot_path.exists() and plot_path.stat().st_size > 1000


def test_transpose_score_to_canonical_key() -> None:
    # Unambiguous G major tonic-triad progression -> should transpose to C major
    g_major = stream.Stream(
        [note.Note(p, quarterLength=1.0) for p in ["G4", "B4", "D5", "G4", "C5", "D5", "F#5", "G5", "G4"]]
    )
    transposed = transpose_score_to_canonical_key(g_major)
    detected = transposed.analyze("key")
    assert detected.tonic.name == "C"
    assert detected.mode == "major"

