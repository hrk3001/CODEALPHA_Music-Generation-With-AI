"""Dataset collection helper using music21's built-in classical corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from music21 import corpus, instrument, stream

from src.config import PipelineConfig


def export_corpus_to_midi(
    output_dir: Path,
    composer: str = "bach",
    max_files: int = 60,
    chordify: bool = True,
    overwrite: bool = False,
) -> list[Path]:
    """Export pieces from music21's built-in corpus into local MIDI files.

    Args:
        output_dir: Directory where ``.mid`` files will be written.
        composer: Composer name in ``music21.corpus`` (e.g., ``"bach"``).
        max_files: Maximum number of pieces to export.
        chordify: When True, reduces multi-part scores into a single Piano
            stream containing both single notes and chords.
        overwrite: Whether to regenerate existing ``.mid`` files.

    Returns:
        List of paths to the exported MIDI files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_paths = corpus.getComposer(composer)
    if not corpus_paths:
        raise ValueError(f"No pieces found in music21 corpus for composer '{composer}'.")

    exported: list[Path] = []
    for idx, corpus_path in enumerate(corpus_paths[:max_files]):
        stem = Path(str(corpus_path)).stem
        midi_path = output_dir / f"{idx:03d}_{stem}.mid"
        if midi_path.exists() and not overwrite:
            exported.append(midi_path)
            continue

        score = corpus.parse(corpus_path)
        if chordify:
            reduced = score.chordify()
            # Ensure a clean single-instrument Piano stream
            piano_stream = stream.Part()
            piano_stream.insert(0, instrument.Piano())
            for elem in reduced.flatten().notesAndRests:
                piano_stream.insert(elem.offset, elem)
            target_score = stream.Score([piano_stream])
        else:
            target_score = score

        target_score.write("midi", fp=str(midi_path))
        exported.append(midi_path)

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export music21 corpus pieces to MIDI.")
    parser.add_argument("--composer", default="bach", help="music21 corpus composer name")
    parser.add_argument("--max-files", type=int, default=60, help="Maximum MIDI files to export")
    parser.add_argument("--output-dir", type=Path, default=Path("data/midi"), help="Output MIDI folder")
    parser.add_argument("--no-chordify", action="store_true", help="Keep original multi-part layout")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing MIDI files")
    args = parser.parse_args()

    cfg = PipelineConfig(midi_dir=args.output_dir, corpus_composer=args.composer, max_corpus_files=args.max_files)
    files = export_corpus_to_midi(
        output_dir=cfg.midi_dir,
        composer=cfg.corpus_composer,
        max_files=cfg.max_corpus_files,
        chordify=not args.no_chordify,
        overwrite=args.overwrite,
    )
    print(f"Exported/verified {len(files)} MIDI files in {cfg.midi_dir}")


if __name__ == "__main__":
    main()
