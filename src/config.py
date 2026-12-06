"""Configuration defaults for the AI Music Generation LSTM pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    """Hyperparameters and filesystem paths for data, training, and generation."""

    # Paths
    midi_dir: Path = Path("data/midi")
    artifacts_dir: Path = Path("artifacts")
    outputs_dir: Path = Path("outputs")

    # Data collection (music21 built-in corpus)
    corpus_composer: str = "bach"
    max_corpus_files: int = 250

    # Preprocessing & representation
    sequence_length: int = 50
    include_duration: bool = True
    include_rests: bool = True
    transpose_to_c: bool = True
    duration_step: float = 0.25  # Quantize durations to 16th-note multiples
    default_offset_step: float = 0.5
    validation_split: float = 0.15

    # Model architecture
    use_embedding: bool = True
    embedding_dim: int = 128
    lstm_units: tuple[int, int, int] = (256, 512, 256)
    dense_units: int = 256
    dropout_rate: float = 0.3

    # Training
    optimizer: str = "adam"  # "adam" or "rmsprop"
    learning_rate: float = 1e-3
    clipnorm: float = 1.0
    batch_size: int = 64
    epochs: int = 100
    early_stopping_patience: int = 10
    lr_reduce_patience: int = 3
    lr_reduce_factor: float = 0.5
    min_learning_rate: float = 1e-5
    random_seed: int = 42

    # Generation & export
    generate_length: int = 300
    temperature: float = 0.8
    export_wav: bool = True
    sample_rate: int = 44100

    # Derived filenames
    vocab_filename: str = "vocab.json"
    sequences_filename: str = "sequences.npz"
    checkpoint_filename: str = "best_model.keras"
    loss_plot_filename: str = "loss_curve.png"
    history_filename: str = "training_history.json"
    output_midi_filename: str = "generated.mid"
    output_wav_filename: str = "generated.wav"

    @property
    def vocab_path(self) -> Path:
        return self.artifacts_dir / self.vocab_filename

    @property
    def sequences_path(self) -> Path:
        return self.artifacts_dir / self.sequences_filename

    @property
    def checkpoint_path(self) -> Path:
        return self.artifacts_dir / self.checkpoint_filename

    @property
    def loss_plot_path(self) -> Path:
        return self.artifacts_dir / self.loss_plot_filename

    @property
    def history_path(self) -> Path:
        return self.artifacts_dir / self.history_filename

    @property
    def output_midi_path(self) -> Path:
        return self.outputs_dir / self.output_midi_filename

    @property
    def output_wav_path(self) -> Path:
        return self.outputs_dir / self.output_wav_filename

    def ensure_dirs(self) -> None:
        self.midi_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
