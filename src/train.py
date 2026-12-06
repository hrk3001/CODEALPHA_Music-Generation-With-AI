"""Training orchestration with ModelCheckpoint, EarlyStopping, and loss plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.config import PipelineConfig
from src.model import build_lstm_model
from src.preprocess import load_vocab, prepare_dataset


def plot_loss_curves(history: dict[str, list[float]], output_path: Path) -> None:
    """Save training and validation loss/accuracy plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Categorical Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if "accuracy" in history:
        axes[1].plot(epochs, history["accuracy"], label="Train Accuracy", linewidth=2)
    if "val_accuracy" in history:
        axes[1].plot(epochs, history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[1].set_title("Next-Token Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(cfg: PipelineConfig, reprocess: bool = False) -> dict[str, list[float]]:
    """Preprocess (if needed), train the LSTM, save best weights and loss plot."""
    cfg.ensure_dirs()

    if reprocess or not (cfg.sequences_path.exists() and cfg.vocab_path.exists()):
        artifacts = prepare_dataset(cfg)
        X_train, y_train = artifacts.X_train, artifacts.y_train
        X_val, y_val = artifacts.X_val, artifacts.y_val
        vocab = artifacts.vocab
    else:
        vocab, _, _, meta = load_vocab(cfg.vocab_path)
        data = np.load(cfg.sequences_path)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        cfg.sequence_length = int(meta["sequence_length"])
        cfg.use_embedding = bool(meta["use_embedding"])

    n_vocab = len(vocab)
    print(
        f"Dataset ready: {len(X_train)} train windows, {len(X_val)} val windows, "
        f"vocab={n_vocab}, seq_len={cfg.sequence_length}, embedding={cfg.use_embedding}"
    )

    model = build_lstm_model(
        n_vocab=n_vocab,
        sequence_length=cfg.sequence_length,
        use_embedding=cfg.use_embedding,
        embedding_dim=cfg.embedding_dim,
        lstm_units=cfg.lstm_units,
        dense_units=cfg.dense_units,
        dropout_rate=cfg.dropout_rate,
        optimizer_name=cfg.optimizer,
        learning_rate=cfg.learning_rate,
        clipnorm=cfg.clipnorm,
    )
    model.summary()

    callbacks = [
        ModelCheckpoint(
            filepath=str(cfg.checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.lr_reduce_factor,
            patience=cfg.lr_reduce_patience,
            min_lr=cfg.min_learning_rate,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    history = {k: [float(v) for v in vals] for k, vals in history_obj.history.items()}
    cfg.history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_loss_curves(history, cfg.loss_plot_path)
    print(f"Saved best model to {cfg.checkpoint_path} and loss plot to {cfg.loss_plot_path}")
    return history
