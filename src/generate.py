"""Autoregressive sequence generation, temperature sampling, and MIDI/WAV export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi
from music21 import chord, instrument, note, pitch, stream
from scipy.io import wavfile
from tensorflow.keras.models import load_model

from src.config import PipelineConfig
from src.preprocess import load_vocab


def sample_with_temperature(
    probs: np.ndarray,
    temperature: float = 0.8,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample a vocabulary index from predicted probabilities using temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be strictly positive.")

    probs_arr = np.asarray(probs, dtype=np.float64)
    if temperature < 1e-4:
        return int(np.argmax(probs_arr))

    log_probs = np.log(np.clip(probs_arr, 1e-12, 1.0)) / float(temperature)
    log_probs -= np.max(log_probs)
    exp_probs = np.exp(log_probs)
    scaled = exp_probs / np.sum(exp_probs)

    generator = rng or np.random.default_rng()
    return int(generator.choice(len(scaled), p=scaled))


def token_to_element(
    token: str,
    default_duration: float = 0.5,
) -> note.Note | chord.Chord | note.Rest:
    """Convert a vocabulary token back into a music21 Note, Chord, or Rest."""
    if "|" in token:
        base, dur_str = token.split("|", 1)
        dur = float(dur_str)
    else:
        base = token
        dur = float(default_duration)

    if base == "REST":
        return note.Rest(quarterLength=dur)

    if "." in base or base.isdigit():
        pitches = []
        for raw in base.split("."):
            val = int(raw)
            if 0 <= val < 12:
                pitches.append(pitch.Pitch(pitchClass=val, octave=4))
            else:
                pitches.append(pitch.Pitch(midi=val))
        return chord.Chord(pitches, quarterLength=dur)

    return note.Note(base, quarterLength=dur)


def tokens_to_midi(
    tokens: list[str],
    output_midi_path: Path,
    use_token_duration: bool = True,
    default_offset_step: float = 0.5,
) -> Path:
    """Assemble generated tokens into a music21 Stream and write a MIDI file."""
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)
    music_stream = stream.Stream()
    music_stream.insert(0.0, instrument.Piano())

    offset = 0.0
    for tok in tokens:
        elem = token_to_element(tok, default_duration=default_offset_step)
        elem.offset = offset
        music_stream.insert(offset, elem)
        step = float(elem.quarterLength) if use_token_duration else default_offset_step
        offset += max(0.125, step)

    music_stream.write("midi", fp=str(output_midi_path))
    return output_midi_path


def export_midi_to_wav(
    midi_path: Path,
    wav_path: Path,
    sample_rate: int = 44100,
) -> Path:
    """Render a MIDI file to a normalized 16-bit PCM WAV file via pretty_midi."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    audio = pm.synthesize(fs=sample_rate)

    if audio.size == 0:
        audio = np.zeros(sample_rate, dtype=np.float32)

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.9

    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(wav_path), sample_rate, pcm16)
    return wav_path


def generate_music(
    cfg: PipelineConfig,
    seed_index: int | None = None,
) -> tuple[list[str], Path, Path | None]:
    """Generate a note/chord sequence from a trained LSTM and export MIDI/WAV."""
    if not cfg.checkpoint_path.exists():
        raise FileNotFoundError(f"Trained model not found at '{cfg.checkpoint_path}'. Run training first.")
    if not cfg.vocab_path.exists() or not cfg.sequences_path.exists():
        raise FileNotFoundError("Vocabulary or sequence cache missing. Run preprocessing/training first.")

    vocab, _, idx_to_token, meta = load_vocab(cfg.vocab_path)
    n_vocab = len(vocab)
    seq_len = int(meta["sequence_length"])
    use_embedding = bool(meta["use_embedding"])
    include_duration = bool(meta.get("include_duration", cfg.include_duration))
    default_offset_step = float(meta.get("default_offset_step", cfg.default_offset_step))

    data = np.load(cfg.sequences_path)
    X_pool = data["X_val"] if len(data["X_val"]) > 0 else data["X_train"]

    rng = np.random.default_rng(cfg.random_seed)
    idx = int(rng.integers(0, len(X_pool))) if seed_index is None else seed_index % len(X_pool)

    if use_embedding:
        seed_indices = [int(x) for x in X_pool[idx].tolist()]
    else:
        seed_indices = [int(round(float(x) * n_vocab)) for x in X_pool[idx].reshape(-1).tolist()]

    model = load_model(str(cfg.checkpoint_path))
    generated_tokens: list[str] = []
    window = list(seed_indices)

    for _ in range(cfg.generate_length):
        if use_embedding:
            model_input = np.asarray(window, dtype=np.int32).reshape(1, seq_len)
        else:
            model_input = np.asarray(window, dtype=np.float32).reshape(1, seq_len, 1) / float(n_vocab)

        probs = model.predict(model_input, verbose=0)[0]
        next_idx = sample_with_temperature(probs, temperature=cfg.temperature, rng=rng)
        generated_tokens.append(idx_to_token[next_idx])
        window = window[1:] + [next_idx]

    midi_path = tokens_to_midi(
        generated_tokens,
        output_midi_path=cfg.output_midi_path,
        use_token_duration=include_duration,
        default_offset_step=default_offset_step,
    )

    wav_path: Path | None = None
    if cfg.export_wav:
        wav_path = export_midi_to_wav(midi_path, cfg.output_wav_path, sample_rate=cfg.sample_rate)

    return generated_tokens, midi_path, wav_path
