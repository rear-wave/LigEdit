"""Nightly main-model trainer using train_data plus correction data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from feedback_store import CLASS_NAMES, FeedbackStore, waveform_digest
from lig_editor import SaveLigFile
from lig_parser import ReadLigFileWithOffsets
from tools.export_ligclassify_model import _work_around_broken_windows_asyncio
from tools.export_main_model import export_main_model


_DISTANCE_RE = re.compile(r"(?<!\d)(\d{1,4})[-_](\d{1,4})km", re.IGNORECASE)


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class MainTrainingStatus:
    def __init__(self, path: Path):
        self.path = path
        self.started_at = _timestamp()

    def write(self, status: str, reason: str, **extra) -> None:
        _atomic_json(
            self.path,
            {
                "status": status,
                "running": status in {"preparing", "training", "exporting"},
                "reason": reason,
                "time": _timestamp(),
                "started_at": self.started_at,
                **extra,
            },
        )


class MainTrainingLock:
    def __init__(self, path: Path):
        self.path = path
        self.descriptor = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.descriptor = os.open(
                self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
        except FileExistsError:
            if time.time() - self.path.stat().st_mtime < 36 * 60 * 60:
                raise RuntimeError("另一个主模型训练任务仍在运行")
            self.path.unlink(missing_ok=True)
            self.descriptor = os.open(
                self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
        os.write(self.descriptor, f"{os.getpid()} {_timestamp()}\n".encode())
        os.close(self.descriptor)
        self.descriptor = None
        return self

    def __exit__(self, *_args):
        if self.descriptor is not None:
            os.close(self.descriptor)
        self.path.unlink(missing_ok=True)


def _replace_dataset_view(view: Path) -> None:
    if view.exists():
        resolved = view.resolve()
        expected_parent = view.parent.resolve()
        if resolved.parent != expected_parent or view.name != "dataset":
            raise RuntimeError(f"拒绝清理意外的数据视图路径: {view}")
        shutil.rmtree(view)
    view.mkdir(parents=True)


def _link_labelled_root(source_root: Path, view: Path, group: str) -> int:
    count = 0
    for label in CLASS_NAMES:
        label_root = source_root / label
        if not label_root.is_dir():
            continue
        for source in label_root.rglob("*.lig"):
            relative = source.relative_to(label_root)
            if label != "IC" and not _DISTANCE_RE.search(relative.as_posix()):
                continue
            target = view / label / group / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError as error:
                raise RuntimeError(
                    f"无法为训练数据创建硬链接（源和纠错目录需位于同一磁盘）: "
                    f"{source}"
                ) from error
            count += 1
    return count


def _source_candidates(train_root: Path, correction_root: Path) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    for root in (train_root, correction_root):
        for path in root.rglob("*.lig"):
            relative = path.relative_to(root).as_posix()
            if relative.startswith((".ligedit/", "exports/")):
                continue
            result.setdefault(path.name.casefold(), []).append(path)
    return result


def _export_feedback_pieces(
    train_root: Path,
    correction_root: Path,
    feedback_dir: Path,
    view: Path,
) -> tuple[int, int]:
    store = FeedbackStore(feedback_dir / "feedback.sqlite3")
    records, failures = store.list_records_with_failures(enabled_only=True)
    candidates = _source_candidates(train_root, correction_root)
    document_cache: dict[Path, tuple] = {}
    exported = 0
    skipped = len(failures)
    for record in records:
        match = None
        for candidate in candidates.get(record.source_name.casefold(), []):
            try:
                document = document_cache.get(candidate)
                if document is None:
                    document = ReadLigFileWithOffsets(candidate)
                    document_cache[candidate] = document
                _header, pieces, _raw, _offsets, _header_size = document
                if record.piece_index >= len(pieces):
                    continue
                event_time, piece = pieces[record.piece_index]
                if str(event_time) != record.event_time:
                    continue
                if waveform_digest(piece.get("0")) != record.waveform_hash:
                    continue
                match = candidate, document
                break
            except (OSError, ValueError, IndexError):
                continue
        if match is None:
            skipped += 1
            continue
        _candidate, document = match
        _header, pieces, raw, offsets, header_size = document
        deleted = [
            index for index in range(len(pieces)) if index != record.piece_index
        ]
        target_parent = view / record.corrected_label / "feedback"
        if record.corrected_label != "IC":
            intervals = _DISTANCE_RE.findall(str(_candidate))
            valid = [
                (int(low), int(high))
                for low, high in intervals
                if 0 <= int(low) < int(high) <= 3000
                and int(low) % 100 == 0
                and int(high) - int(low) == 100
            ]
            if not valid:
                # The current multi-task trainer requires a distance label for
                # every non-IC sample; do not invent one from an unlabeled path.
                skipped += 1
                continue
            low, high = valid[-1]
            target_parent /= f"{low}-{high}km"
        target = target_parent / f"{record.waveform_hash}.lig"
        target.parent.mkdir(parents=True, exist_ok=True)
        SaveLigFile(target, raw, header_size, offsets, deleted)
        exported += 1
    return exported, skipped


def build_combined_dataset(
    train_root: Path,
    correction_root: Path,
    feedback_dir: Path,
    view: Path,
) -> dict:
    """Create a space-efficient, label-preserving nightly training view."""
    _replace_dataset_view(view)
    train_files = _link_labelled_root(train_root, view, "primary")
    correction_files = _link_labelled_root(correction_root, view, "correction")
    feedback_pieces, skipped_feedback = _export_feedback_pieces(
        train_root, correction_root, feedback_dir, view
    )
    return {
        "train_files": train_files,
        "correction_files": correction_files,
        "feedback_pieces": feedback_pieces,
        "skipped_feedback": skipped_feedback,
    }


def _cleanup_old_runs(runs_dir: Path, keep: int = 3) -> None:
    runs = sorted(
        (path for path in runs_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    for path in runs[max(1, keep):]:
        resolved = path.resolve()
        if resolved.parent != runs_dir.resolve():
            raise RuntimeError(f"拒绝清理意外的训练目录: {path}")
        shutil.rmtree(path)


def run(args) -> dict:
    repository_root = Path(args.repository_root).resolve()
    train_root = Path(args.train_data).resolve()
    correction_root = Path(args.correction_data).resolve()
    feedback_dir = Path(args.feedback_dir).resolve()
    ligclassify_root = Path(args.ligclassify_root).resolve()
    main_dir = feedback_dir / "main_model"
    work_dir = main_dir / "work"
    view = work_dir / "dataset"
    runs_dir = main_dir / "runs"
    status = MainTrainingStatus(main_dir / "status.json")
    runs_dir.mkdir(parents=True, exist_ok=True)

    with MainTrainingLock(main_dir / "training.lock"):
        status.write("preparing", "正在合并训练集与纠错数据集")
        data_summary = build_combined_dataset(
            train_root, correction_root, feedback_dir, view
        )
        if data_summary["train_files"] == 0:
            raise RuntimeError("训练集中没有可用的 .lig 文件")

        run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = runs_dir / run_name
        status.write(
            "training",
            "正在使用合并数据重新训练主模型",
            data=data_summary,
            output=str(output),
        )
        _work_around_broken_windows_asyncio()
        sys.path.insert(0, str(ligclassify_root))
        try:
            import train as ligclassify_train

            training_args = ligclassify_train.build_parser().parse_args([
                "--task_data", str(view),
                "--output", str(output),
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--patience", str(args.patience),
                "--samples_per_epoch", str(args.samples_per_epoch),
                "--num_workers", "0",
            ] + (["--no_amp"] if args.no_amp else []))
            metrics = ligclassify_train.run_training(training_args)
        finally:
            try:
                sys.path.remove(str(ligclassify_root))
            except ValueError:
                pass

        status.write(
            "exporting",
            "训练完成，正在校验并激活 ONNX 主模型",
            data=data_summary,
            output=str(output),
        )
        metadata = export_main_model(
            output / "model.pt",
            main_dir / "current.onnx",
            main_dir / "current.json",
            ligclassify_root,
        )
        result = {
            "data": data_summary,
            "output": str(output),
            "best_epoch": metrics.get("best_epoch"),
            "best_score": metrics.get("best_score"),
            "model_hash": metadata["onnx_sha256"],
        }
        status.write("activated", "新主模型已激活", **result)
        _cleanup_old_runs(runs_dir, keep=args.keep_runs)
        return result


def build_parser() -> argparse.ArgumentParser:
    desktop = Path.home() / "Desktop"
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", default=repository)
    parser.add_argument("--train-data", default=desktop / "train_data")
    parser.add_argument("--correction-data", default=desktop / "correct_data")
    parser.add_argument(
        "--feedback-dir", default=desktop / "correct_data" / ".ligedit"
    )
    parser.add_argument("--ligclassify-root", default=desktop / "ligClassify")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--samples-per-epoch", type=int, default=120000)
    parser.add_argument("--keep-runs", type=int, default=3)
    parser.add_argument("--no-amp", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    status_path = Path(args.feedback_dir) / "main_model" / "status.json"
    status = MainTrainingStatus(status_path)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        status.write("failed", f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
