"""LSTM sequence model builder for next-note/chord prediction."""

from __future__ import annotations

from tensorflow.keras import Input, Sequential
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam, RMSprop


def build_lstm_model(
    n_vocab: int,
    sequence_length: int = 100,
    use_embedding: bool = True,
    embedding_dim: int = 128,
    lstm_units: tuple[int, int, int] = (256, 512, 256),
    dense_units: int = 256,
    dropout_rate: float = 0.3,
    optimizer_name: str = "adam",
    learning_rate: float = 1e-3,
    clipnorm: float | None = 1.0,
    label_smoothing: float = 0.05,
) -> Sequential:
    """Build and compile the 3-layer LSTM architecture.

    When ``use_embedding`` is True, integer token indices of shape
    ``(sequence_length,)`` are mapped into dense vectors before the LSTM stack.
    When False, it uses the raw normalized input shape ``(sequence_length, 1)``.
    """
    u1, u2, u3 = lstm_units
    layers = []

    if use_embedding:
        layers.append(Input(shape=(sequence_length,), dtype="int32"))
        layers.append(Embedding(input_dim=n_vocab, output_dim=embedding_dim))
    else:
        layers.append(Input(shape=(sequence_length, 1), dtype="float32"))

    layers.extend(
        [
            LSTM(u1, return_sequences=True),
            Dropout(dropout_rate),
            LSTM(u2, return_sequences=True),
            Dropout(dropout_rate),
            LSTM(u3),
            Dense(dense_units, activation="relu"),
            Dropout(dropout_rate),
            Dense(n_vocab, activation="softmax"),
        ]
    )

    model = Sequential(layers)

    opt_key = optimizer_name.lower()
    opt_kwargs = {"learning_rate": learning_rate}
    if clipnorm is not None and clipnorm > 0:
        opt_kwargs["clipnorm"] = clipnorm

    if opt_key == "adam":
        optimizer = Adam(**opt_kwargs)
    elif opt_key == "rmsprop":
        optimizer = RMSprop(**opt_kwargs)
    else:
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Choose 'adam' or 'rmsprop'.")

    model.compile(
        loss=CategoricalCrossentropy(label_smoothing=label_smoothing),
        optimizer=optimizer,
        metrics=["accuracy"],
    )
    return model
