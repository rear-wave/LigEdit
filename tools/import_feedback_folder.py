#!/usr/bin/env python3
"""Import labelled .lig waveforms into LigEdit's local feedback database."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from classify_module import classify_batch_detailed, get_base_model_hash
from feedback_store import CLASS_NAMES, FeedbackStore, default_feedback_dir
from feedback_training import run_feedback_training
from lig_parser import ReadLigFileWithOffsets


@dataclass(frozen=True)
class ImportSummary:
    file_count: int
    piece_count: int
    imported_count: int
    database_count: int
    training_status: str | None = None
    training_generation: int | None = None


def collect_waveforms(input_dir: str | Path):
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    lig_files = sorted(root.rglob("*.lig"))
    if not lig_files:
        raise FileNotFoundError(f"no .lig files found in {root}")

    records = []
    for path in lig_files:
        _header, pieces, _raw, _offsets, _header_size = ReadLigFileWithOffsets(path)
        for piece_index, (time_key, piece_data) in enumerate(pieces):
            if "0" not in piece_data:
                raise ValueError(f"missing channel 0: {path} piece {piece_index + 1}")
            waveform = np.asarray(piece_data["0"], dtype=np.uint16)
            if waveform.ndim != 1 or waveform.size == 0:
                raise ValueError(f"invalid waveform: {path} piece {piece_index + 1}")
            records.append((path, piece_index, str(time_key), waveform))
    return lig_files, records


def import_feedback_folder(
    input_dir: str | Path,
    corrected_label: str,
    feedback_dir: str | Path | None = None,
    batch_size: int = 256,
    train: bool = False,
    progress=print,
) -> ImportSummary:
    if corrected_label not in CLASS_NAMES:
        raise ValueError(f"label must be one of {CLASS_NAMES}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    lig_files, records = collect_waveforms(input_dir)
    root = Path(feedback_dir) if feedback_dir else default_feedback_dir()
    store = FeedbackStore(root / "feedback.sqlite3")
    model_hash = get_base_model_hash()
    if not model_hash:
        raise RuntimeError("base model is unavailable")

    imported = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        predictions = classify_batch_detailed(
            [record[3] for record in batch], batch_size=batch_size
        )
        for (path, piece_index, event_time, waveform), prediction in zip(
            batch, predictions
        ):
            store.upsert_feedback(
                waveform=waveform,
                source_name=path.name,
                piece_index=piece_index,
                event_time=event_time,
                base_model_hash=model_hash,
                base_label=prediction.label,
                base_confidence=prediction.confidence,
                probabilities=prediction.probabilities,
                corrected_label=corrected_label,
            )
            imported += 1
        progress(f"已导入 {imported}/{len(records)} 个波形")

    outcome = run_feedback_training(root) if train else None
    return ImportSummary(
        file_count=len(lig_files),
        piece_count=len(records),
        imported_count=imported,
        database_count=len(store.list_records()),
        training_status=None if outcome is None else outcome.status,
        training_generation=None if outcome is None else outcome.generation,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--label", choices=CLASS_NAMES, required=True)
    parser.add_argument("--feedback-dir", type=Path, default=default_feedback_dir())
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        files, records = collect_waveforms(args.input_dir)
        print(f"预检通过：{len(files)} 个文件，{len(records)} 个波形")
        return 0

    summary = import_feedback_folder(
        input_dir=args.input_dir,
        corrected_label=args.label,
        feedback_dir=args.feedback_dir,
        batch_size=args.batch_size,
        train=args.train,
    )
    print(
        f"完成：文件={summary.file_count}，片段={summary.piece_count}，"
        f"导入={summary.imported_count}，数据库={summary.database_count}，"
        f"训练={summary.training_status or '未执行'}，"
        f"代次={summary.training_generation}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
