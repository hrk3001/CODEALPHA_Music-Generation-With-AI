"""MIDI parsing, tokenization, vocabulary building, and sequence windowing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from music21 import chord, converter, instrument, note

from src.config import PipelineConfig


@dataclass
class DatasetArtifacts:
    """Processed training/validation arrays and vocabulary mappings."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    vocab: list[str]
    token_to_idx: dict[str, int]
    idx_to_token: dict[int, str]
    total_tokens: int


def quantize_duration(quarter_length: float, step: float = 0.25, max_duration: float = 4.0) -> float:
    """Snap a note/chord duration to the nearest quantized step."""
    if quarter_length <= 0:
        return step
    snapped = round(float(quarter_length) / step) * step
    snapped = max(step, min(max_duration, snapped))
    return round(snapped, 4)


def element_to_token(
    element: object,
    include_duration: bool = True,
    include_rests: bool = True,
    duration_step: float = 0.25,
) -> str | None:
    """Convert a music21 Note, Chord, or Rest into a string token."""
    base: str | None = None
    if isinstance(element, note.Note):
        base = str(element.pitch)
    elif isinstance(element, chord.Chord):
        base = ".".join(str(p) for p in element.normalOrder)
    elif include_rests and isinstance(element, note.Rest):
        base = "REST"

    if base is None:
        return None

    if not include_duration:
        return base

    dur = quantize_duration(element.duration.quarterLength, step=duration_step)
    return f"{base}|{dur:g}"


def transpose_score_to_canonical_key(score: object) -> object:
    """Transpose major pieces to C major and minor pieces to A minor.

    Uses minimal semitone shift in [-6, 6] to keep registers consistent.
    """
    try:
        detected = score.analyze("key")
    except Exception:
        return score

    target_pc = 0 if detected.mode == "major" else 9  # C=0, A=9
    semitones = (target_pc - detected.tonic.pitchClass + 6) % 12 - 6
    if semitones == 0:
        return score
    return score.transpose(semitones)


def parse_midi_files(
    midi_dir: Path,
    include_duration: bool = True,
    include_rests: bool = True,
    duration_step: float = 0.25,
    transpose_to_c: bool = True,
) -> list[list[str]]:
    """Parse all MIDI files in a directory into per-file token sequences."""
    midi_paths = sorted(
        list(midi_dir.glob("*.mid")) + list(midi_dir.glob("*.midi"))
    )
    if not midi_paths:
        raise FileNotFoundError(
            f"No .mid or .midi files found in '{midi_dir}'. "
            "Run data collection first or place MIDI files in that folder."
        )

    sequences: list[list[str]] = []
    for path in midi_paths:
        try:
            score = converter.parse(str(path))
            if transpose_to_c:
                score = transpose_score_to_canonical_key(score)
        except Exception as exc:
            print(f"[warn] Skipping unreadable MIDI '{path.name}': {exc}")
            continue

        parts = instrument.partitionByInstrument(score)
        if parts and parts.parts:
            elements = parts.parts[0].recurse()
        else:
            elements = score.flatten().notesAndRests

        file_tokens: list[str] = []
        for elem in elements:
            tok = element_to_token(
                elem,
                include_duration=include_duration,
                include_rests=include_rests,
                duration_step=duration_step,
            )
            if tok is not None:
                file_tokens.append(tok)

        if file_tokens:
            sequences.append(file_tokens)

    if not sequences:
        raise ValueError(f"Parsed 0 valid note/chord tokens from '{midi_dir}'.")

    return sequences


def build_training_windows(
    file_sequences: list[list[str]],
    vocab: list[str],
    sequence_length: int = 100,
    use_embedding: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice per-file token streams into sliding input windows and next-token targets."""
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    n_vocab = len(vocab)

    raw_X: list[list[int]] = []
    raw_y: list[int] = []

    for tokens in file_sequences:
        if len(tokens) <= sequence_length:
            continue
        encoded = [token_to_idx[t] for t in tokens]
        for i in range(len(encoded) - sequence_length):
            raw_X.append(encoded[i : i + sequence_length])
            raw_y.append(encoded[i + sequence_length])

    if not raw_X:
        raise ValueError(
            f"No training windows produced (sequence_length={sequence_length}). "
            "Add more MIDI data or reduce sequence_length."
        )

    X_arr = np.asarray(raw_X, dtype=np.int32 if use_embedding else np.float32)
    if not use_embedding:
        X_arr = X_arr.reshape((len(X_arr), sequence_length, 1)) / float(n_vocab)

    y_indices = np.asarray(raw_y, dtype=np.int32)
    y_one_hot = np.eye(n_vocab, dtype=np.float32)[y_indices]
    return X_arr, y_one_hot


def prepare_dataset(cfg: PipelineConfig) -> DatasetArtifacts:
    """Run full preprocessing, split train/val, and persist vocab + arrays."""
    cfg.ensure_dirs()
    file_sequences = parse_midi_files(
        cfg.midi_dir,
        include_duration=cfg.include_duration,
        include_rests=cfg.include_rests,
        duration_step=cfg.duration_step,
        transpose_to_c=cfg.transpose_to_c,
    )

    all_tokens = [tok for seq in file_sequences for tok in seq]
    vocab = sorted(set(all_tokens))
    token_to_idx = {tok: i for i, tok in enumerate(vocab)}
    idx_to_token = {i: tok for i, tok in enumerate(vocab)}

    rng = np.random.default_rng(cfg.random_seed)
    eligible = [seq for seq in file_sequences if len(seq) > cfg.sequence_length]
    if not eligible:
        raise ValueError(
            f"No sequences longer than sequence_length={cfg.sequence_length} found."
        )

    # Prefer file-level train/val split to prevent adjacent-window leakage
    if len(eligible) >= 4:
        file_perm = rng.permutation(len(eligible))
        n_val_files = max(1, int(round(len(eligible) * cfg.validation_split)))
        n_val_files = min(n_val_files, len(eligible) - 1)
        val_seqs = [eligible[i] for i in file_perm[:n_val_files]]
        train_seqs = [eligible[i] for i in file_perm[n_val_files:]]

        X_train, y_train = build_training_windows(
            file_sequences=train_seqs,
            vocab=vocab,
            sequence_length=cfg.sequence_length,
            use_embedding=cfg.use_embedding,
        )
        X_val, y_val = build_training_windows(
            file_sequences=val_seqs,
            vocab=vocab,
            sequence_length=cfg.sequence_length,
            use_embedding=cfg.use_embedding,
        )
        train_perm = rng.permutation(len(X_train))
        X_train, y_train = X_train[train_perm], y_train[train_perm]
    else:
        X, y = build_training_windows(
            file_sequences=eligible,
            vocab=vocab,
            sequence_length=cfg.sequence_length,
            use_embedding=cfg.use_embedding,
        )
        perm = rng.permutation(len(X))
        X, y = X[perm], y[perm]
        val_size = max(1, int(len(X) * cfg.validation_split))
        if val_size >= len(X):
            val_size = max(1, len(X) // 5)
        split_idx = len(X) - val_size
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

    vocab_payload = {
        "vocab": vocab,
        "sequence_length": cfg.sequence_length,
        "include_duration": cfg.include_duration,
        "include_rests": cfg.include_rests,
        "transpose_to_c": cfg.transpose_to_c,
        "duration_step": cfg.duration_step,
        "default_offset_step": cfg.default_offset_step,
        "use_embedding": cfg.use_embedding,
    }
    cfg.vocab_path.write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")

    np.savez_compressed(
        cfg.sequences_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    return DatasetArtifacts(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        vocab=vocab,
        token_to_idx=token_to_idx,
        idx_to_token=idx_to_token,
        total_tokens=len(all_tokens),
    )


def load_vocab(vocab_path: Path) -> tuple[list[str], dict[str, int], dict[int, str], dict]:
    """Load vocabulary and preprocessing metadata from JSON."""
    payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab: list[str] = payload["vocab"]
    token_to_idx = {tok: i for i, tok in enumerate(vocab)}
    idx_to_token = {i: tok for i, tok in enumerate(vocab)}
    return vocab, token_to_idx, idx_to_token, payload
