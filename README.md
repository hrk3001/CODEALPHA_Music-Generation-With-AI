# AI Music Generation — LSTM + `music21`

An end-to-end symbolic music generation project that parses single-instrument classical MIDI files with `music21`, trains a stacked 3-layer LSTM to predict the next note, chord, or rest, and exports temperature-sampled compositions as `.mid` and `.wav` audio.

## Project Structure

```text
├── main.py                  # CLI entrypoint (collect, preprocess, train, generate, pipeline)
├── requirements.txt         # Python dependencies
├── src/
│   ├── config.py            # Hyperparameters and output paths
│   ├── collect_data.py      # Exports single-instrument classical MIDI files from music21 corpus
│   ├── preprocess.py        # MIDI parsing, pitch+duration+rest tokenization, windowing
│   ├── model.py             # 3-layer LSTM architecture (Embedding or raw normalized input)
│   ├── train.py             # ModelCheckpoint, EarlyStopping, history & loss curve plotting
│   └── generate.py          # Temperature sampling, MIDI stream reconstruction, WAV synthesis
└── tests/
    └── test_pipeline.py     # Unit & round-trip export tests
```

## Architecture

```text
MIDI files (data/midi/*.mid)
   ↓
music21 parsing → notes (C4|0.5), chords (4.7.11|1), rests (REST|0.25)
   ↓
Vocabulary encoding + sliding sequence windows (L = 100)
   ↓
┌─────────────────────────────────────────┐
│ Input (100,) -> Embedding(n_vocab, 128) │  (or --no-embedding for Input (100, 1))
│ LSTM(256, return_sequences=True)        │
│ Dropout(0.3)                            │
│ LSTM(512, return_sequences=True)        │
│ Dropout(0.3)                            │
│ LSTM(256)                               │
│ Dense(256, activation="relu")           │
│ Dropout(0.3)                            │
│ Dense(n_vocab, activation="softmax")    │
└─────────────────────────────────────────┘
   ↓
Temperature-scaled sampling (default T = 0.8)
   ↓
music21 Stream → outputs/generated.mid → outputs/generated.wav
```

## Quick Start

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

### Run the full pipeline

```powershell
python main.py pipeline --max-files 60 --epochs 100 --batch-size 64
```

### Or run stage by stage

```powershell
# 1. Export Bach classical pieces from music21's corpus into data/midi/
python main.py collect --composer bach --max-files 60

# 2. Parse MIDI files, build vocabulary, and create sliding windows
python main.py preprocess --seq-len 100

# 3. Train LSTM with ModelCheckpoint + EarlyStopping + loss curve plot
python main.py train --epochs 100 --batch-size 64 --optimizer adam

# 4. Generate 300 events with temperature sampling -> MIDI + WAV
python main.py generate --gen-len 300 --temperature 0.8
```

### Useful Options

- `--no-embedding`: Use the exact raw normalized `(L, 1)` input shape instead of an `Embedding` layer.
- `--no-duration` / `--no-rests`: Tokenize only pitch/chord names with fixed `+0.5` offsets.
- `--optimizer rmsprop`: Switch from Adam to RMSprop.
- `--lstm-units 128,256,128`: Adjust layer widths for faster CPU experiments.
- `--temperature 0.5` (safer/more structured) vs `--temperature 1.2` (more varied/experimental).

## Running Tests

```powershell
pytest -v
```
