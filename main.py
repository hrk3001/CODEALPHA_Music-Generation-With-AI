"""CLI entrypoint for Task 3 AI Music Generation workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.collect_data import export_corpus_to_midi
from src.config import PipelineConfig
from src.preprocess import prepare_dataset


def parse_lstm_units(raw: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) != 3 or any(p <= 0 for p in parts):
        raise argparse.ArgumentTypeError("lstm-units must be three positive ints, e.g. 256,512,256")
    return parts[0], parts[1], parts[2]


def build_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        midi_dir=args.midi_dir,
        artifacts_dir=args.artifacts_dir,
        outputs_dir=args.outputs_dir,
        corpus_composer=args.composer,
        max_corpus_files=args.max_files,
        sequence_length=args.seq_len,
        include_duration=not args.no_duration,
        include_rests=not args.no_rests,
        transpose_to_c=not args.no_transpose,
        use_embedding=not args.no_embedding,
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        dense_units=args.dense_units,
        dropout_rate=args.dropout,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        clipnorm=args.clipnorm,
        batch_size=args.batch_size,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        generate_length=args.gen_len,
        temperature=args.temperature,
        export_wav=not args.no_wav,
        random_seed=args.seed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Music Generation (LSTM + music21)")
    parser.add_argument(
        "command",
        choices=["collect", "preprocess", "train", "generate", "pipeline"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--midi-dir", type=Path, default=Path("data/midi"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--composer", default="bach", help="music21 corpus composer")
    parser.add_argument("--max-files", type=int, default=250, help="Max corpus MIDI files")
    parser.add_argument("--seq-len", type=int, default=50, help="Input window length (50-100)")
    parser.add_argument("--no-duration", action="store_true", help="Exclude note durations from tokens")
    parser.add_argument("--no-rests", action="store_true", help="Exclude rest tokens")
    parser.add_argument("--no-transpose", action="store_true", help="Disable key transposition to C major / A minor")
    parser.add_argument("--no-embedding", action="store_true", help="Use raw normalized (L, 1) input instead of Embedding")
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--lstm-units", type=parse_lstm_units, default=(256, 512, 256))
    parser.add_argument("--dense-units", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--optimizer", choices=["adam", "rmsprop"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clipnorm", type=float, default=1.0, help="Gradient norm clipping")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10, help="EarlyStopping patience")
    parser.add_argument("--gen-len", type=int, default=300, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--no-wav", action="store_true", help="Skip WAV synthesis export")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reprocess", action="store_true", help="Force reprocessing MIDI files before training")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = build_config(args)

    if args.command == "collect":
        files = export_corpus_to_midi(
            output_dir=cfg.midi_dir,
            composer=cfg.corpus_composer,
            max_files=cfg.max_corpus_files,
        )
        print(f"Collected {len(files)} MIDI files into {cfg.midi_dir}")

    elif args.command == "preprocess":
        artifacts = prepare_dataset(cfg)
        print(
            f"Preprocessed {artifacts.total_tokens} tokens | vocab={len(artifacts.vocab)} | "
            f"train={len(artifacts.X_train)} | val={len(artifacts.X_val)}"
        )

    elif args.command == "train":
        from src.train import train_model

        train_model(cfg, reprocess=args.reprocess)

    elif args.command == "generate":
        from src.generate import generate_music

        tokens, midi_path, wav_path = generate_music(cfg)
        print(f"Generated {len(tokens)} events -> MIDI: {midi_path}" + (f", WAV: {wav_path}" if wav_path else ""))

    elif args.command == "pipeline":
        from src.generate import generate_music
        from src.train import train_model

        files = export_corpus_to_midi(
            output_dir=cfg.midi_dir,
            composer=cfg.corpus_composer,
            max_files=cfg.max_corpus_files,
        )
        print(f"[1/4] Collected {len(files)} MIDI files")
        artifacts = prepare_dataset(cfg)
        print(
            f"[2/4] Preprocessed {artifacts.total_tokens} tokens "
            f"(vocab={len(artifacts.vocab)}, train={len(artifacts.X_train)}, val={len(artifacts.X_val)})"
        )
        train_model(cfg, reprocess=False)
        print("[3/4] Training complete")
        tokens, midi_path, wav_path = generate_music(cfg)
        print(f"[4/4] Generated {len(tokens)} events -> MIDI: {midi_path}" + (f", WAV: {wav_path}" if wav_path else ""))


if __name__ == "__main__":
    main()
