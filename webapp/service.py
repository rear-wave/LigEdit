"""Synchronous application service shared by the API and tests."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePath
import re
from threading import Lock, RLock, Thread
from typing import Any

import numpy as np

from classify_module import (
    apply_feedback_batch,
    classify_batch_detailed,
    get_base_model_hash,
    load_correction_context,
)
from feedback_store import CLASS_NAMES, FeedbackStore, waveform_digest
from feedback_training import run_feedback_training
from lig_editor import SaveLigFile
from lig_parser import (
    ButterFilter,
    ReadLigFileWithOffsets,
    format_time_display,
    time_classifier_display,
)
from webapp.config import WebConfig
from webapp.scheduler import (
    CHINA_TIMEZONE,
    CorrectionTrainingScheduler,
    next_daily_22,
    next_hour,
)


_DISTANCE_RE = re.compile(r"(?<!\d)(\d{1,4})[-_](\d{1,4})km", re.IGNORECASE)


@dataclass
class LigDocument:
    path: Path
    mtime_ns: int
    header: dict
    pieces: list
    raw_data: bytes
    piece_offsets: list
    header_size: int
    base_predictions: list | None = None
    base_model_hash: str | None = None


def _json_scalar(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").rstrip("\x00")
    return value


def _safe_output_name(name: str) -> str:
    name = PurePath(name).name
    if not name.lower().endswith(".lig"):
        name += ".lig"
    name = re.sub(r"[^0-9A-Za-z_.\-\u4e00-\u9fff]", "_", name)
    if name in {"", ".lig"}:
        raise ValueError("invalid output filename")
    return name


def _decimate(values: np.ndarray, max_points: int) -> tuple[list[int], list[float]]:
    """Min/max envelope decimation that keeps narrow lightning peaks visible."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= max_points:
        return list(range(len(values))), values.tolist()
    bucket_count = max(1, max_points // 2)
    edges = np.linspace(0, len(values), bucket_count + 1, dtype=np.int64)
    positions: list[int] = []
    samples: list[float] = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            continue
        bucket = values[start:end]
        minimum = int(np.argmin(bucket)) + int(start)
        maximum = int(np.argmax(bucket)) + int(start)
        for position in sorted((minimum, maximum)):
            positions.append(position)
            samples.append(float(values[position]))
    return positions, samples


class LigEditService:
    def __init__(self, config: WebConfig):
        self.config = config
        self.config.ensure_directories()
        self.feedback_store = FeedbackStore(
            self.config.feedback_dir / "feedback.sqlite3"
        )
        self._cache: OrderedDict[Path, LigDocument] = OrderedDict()
        self._cache_lock = RLock()
        self._inference_lock = Lock()
        self._correction_context = None
        self._correction_signature = None
        self._training_lock = Lock()
        self._training_thread: Thread | None = None
        self._upload_lock = Lock()
        os.environ.setdefault(
            "LIGEDIT_BASE_MODEL_PATH", str(self.config.main_model_path)
        )
        os.environ.setdefault(
            "LIGEDIT_BASE_MODEL_METADATA_PATH",
            str(self.config.main_model_metadata_path),
        )
        self._scheduler = CorrectionTrainingScheduler(
            self.start_training,
            lambda: self.feedback_store.get_state("auto_correction_slot"),
            lambda value: self.feedback_store.set_state(
                "auto_correction_slot", value
            ),
            enabled=self.config.auto_correction_training,
        )

    def start_scheduler(self) -> None:
        self._scheduler.start()

    def stop_scheduler(self) -> None:
        self._scheduler.stop()

    def _resolve_dataset_file(self, dataset: str, relative_path: str) -> Path:
        root = self.config.dataset_root(dataset).resolve()
        candidate = (root / relative_path.replace("\\", "/")).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise PermissionError("path escapes configured dataset") from error
        if candidate.suffix.lower() != ".lig":
            raise ValueError("only .lig files are available")
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate

    def list_files(
        self,
        dataset: str,
        query: str = "",
        offset: int = 0,
        limit: int = 200,
    ) -> dict:
        root = self.config.dataset_root(dataset).resolve()
        query = query.strip().lower()
        offset = max(0, int(offset))
        limit = min(500, max(1, int(limit)))
        matches = []
        for path in root.rglob("*.lig"):
            relative = path.relative_to(root).as_posix()
            if relative.startswith(".ligedit/"):
                continue
            if dataset == "correction" and relative.startswith(
                ("uploads/", "exports/")
            ):
                continue
            if query and query not in relative.lower():
                continue
            matches.append((relative, path))
        matches.sort(key=lambda item: item[0].lower())
        page = matches[offset:offset + limit]
        return {
            "dataset": dataset,
            "total": len(matches),
            "offset": offset,
            "limit": limit,
            "files": [
                {
                    "path": relative,
                    "name": path.name,
                    "size": path.stat().st_size,
                    "modified": datetime.fromtimestamp(
                        path.stat().st_mtime, timezone.utc
                    ).isoformat(),
                }
                for relative, path in page
            ],
        }

    def _load_document(self, dataset: str, relative_path: str) -> LigDocument:
        path = self._resolve_dataset_file(dataset, relative_path)
        mtime_ns = path.stat().st_mtime_ns
        with self._cache_lock:
            cached = self._cache.get(path)
            if cached is not None and cached.mtime_ns == mtime_ns:
                self._cache.move_to_end(path)
                return cached

        header, pieces, raw_data, offsets, header_size = ReadLigFileWithOffsets(path)
        document = LigDocument(
            path=path,
            mtime_ns=mtime_ns,
            header=header,
            pieces=pieces,
            raw_data=raw_data,
            piece_offsets=offsets,
            header_size=header_size,
        )
        with self._cache_lock:
            self._cache[path] = document
            self._cache.move_to_end(path)
            while len(self._cache) > self.config.max_cached_files:
                self._cache.popitem(last=False)
        return document

    def close_document(self, dataset: str, relative_path: str) -> bool:
        """Release a parsed LIG document and its cached model predictions."""
        path = self._resolve_dataset_file(dataset, relative_path).resolve()
        with self._cache_lock:
            return self._cache.pop(path, None) is not None

    @staticmethod
    def _waveforms(document: LigDocument) -> list[np.ndarray]:
        values = []
        for _time_key, piece in document.pieces:
            waveform = np.asarray(piece.get("0", []), dtype=np.uint16)
            values.append(waveform)
        return values

    def _base_predictions(self, document: LigDocument):
        active_hash = get_base_model_hash()
        if (
            document.base_predictions is not None
            and document.base_model_hash is None
        ):
            # Supports pre-classified/injected documents while normal parsed
            # documents always begin without predictions.
            document.base_model_hash = active_hash
        if (
            document.base_predictions is None
            or document.base_model_hash != active_hash
        ):
            with self._inference_lock:
                active_hash = get_base_model_hash()
                if (
                    document.base_predictions is None
                    or document.base_model_hash != active_hash
                ):
                    document.base_predictions = classify_batch_detailed(
                        self._waveforms(document),
                        batch_size=256,
                        daylights=[
                            time_classifier_display(str(event_time)) == "白天"
                            for event_time, _piece in document.pieces
                        ],
                    )
                    document.base_model_hash = get_base_model_hash()
        return document.base_predictions

    def _get_correction_context(self):
        database = self.config.feedback_dir / "feedback.sqlite3"
        active = self.config.feedback_dir / "active.json"
        signature = (
            database.stat().st_mtime_ns if database.exists() else None,
            active.stat().st_mtime_ns if active.exists() else None,
            get_base_model_hash(),
        )
        with self._cache_lock:
            if (
                self._correction_context is None
                or signature != self._correction_signature
            ):
                self._correction_context = load_correction_context(
                    self.config.feedback_dir
                )
                self._correction_signature = signature
            return self._correction_context

    def _invalidate_correction_context(self):
        with self._cache_lock:
            self._correction_context = None
            self._correction_signature = None

    def _effective_predictions(self, document: LigDocument):
        waveforms = self._waveforms(document)
        context = self._get_correction_context()
        return apply_feedback_batch(
            waveforms,
            self._base_predictions(document),
            context=context,
        )

    @staticmethod
    def _piece_metadata(piece: dict) -> dict:
        fields = (
            "version",
            "m_samplingRate",
            "m_numOfData",
            "m_numOfChannel",
            "m_stationID",
            "m_stationName",
            "m_GPSCurrentLocationLat",
            "m_GPSCurrentLocationLon",
            "m_preTriggerNum",
            "m_Range",
        )
        return {field: _json_scalar(piece.get(field)) for field in fields}

    def list_pieces(
        self, dataset: str, relative_path: str, classify: bool = True
    ) -> dict:
        document = self._load_document(dataset, relative_path)
        predictions = self._effective_predictions(document) if classify else None
        summaries = []
        for index, (event_time, piece) in enumerate(document.pieces):
            item = {
                "index": index,
                "event_time": str(event_time),
                "display_time": format_time_display(str(event_time)),
                "daynight": time_classifier_display(str(event_time)),
                "sample_count": int(len(piece.get("0", ()))),
                "station_id": _json_scalar(piece.get("m_stationID")),
            }
            if predictions is not None and index < len(predictions):
                prediction = predictions[index]
                item["classification"] = {
                    "label": prediction.effective_label,
                    "base_label": prediction.base_label,
                    "confidence": prediction.base_confidence,
                    "source": prediction.source,
                    "similarity": prediction.correction_similarity,
                    "probabilities": dict(zip(CLASS_NAMES, prediction.probabilities)),
                    "main_model": {
                        "label": prediction.base_label,
                        "confidence": prediction.base_confidence,
                        "probabilities": dict(
                            zip(CLASS_NAMES, prediction.probabilities)
                        ),
                    },
                    "correction_model": {
                        "label": prediction.effective_label,
                        "applied": prediction.source != "base",
                        "source": prediction.source,
                        "similarity": prediction.correction_similarity,
                    },
                }
            summaries.append(item)
        return {
            "dataset": dataset,
            "path": relative_path,
            "header": {key: _json_scalar(value) for key, value in document.header.items()},
            "piece_count": len(summaries),
            "pieces": summaries,
        }

    def get_piece(
        self,
        dataset: str,
        relative_path: str,
        piece_index: int,
        max_points: int = 4000,
    ) -> dict:
        document = self._load_document(dataset, relative_path)
        if piece_index < 0 or piece_index >= len(document.pieces):
            raise IndexError("piece index is out of range")
        event_time, piece = document.pieces[piece_index]
        raw = np.asarray(piece.get("0", []), dtype=np.float64)
        if raw.size == 0:
            raise ValueError("piece has no waveform channel")
        centered = raw - float(np.mean(raw))
        try:
            filtered = np.asarray(ButterFilter(centered), dtype=np.float64)
        except Exception:
            filtered = centered
        max_points = min(12000, max(200, int(max_points)))
        positions, raw_values = _decimate(centered, max_points)
        filtered_values = [float(filtered[position]) for position in positions]
        sampling_rate = piece.get("m_samplingRate", 5_000_000)
        if not isinstance(sampling_rate, (int, float)) or sampling_rate <= 0:
            sampling_rate = 5_000_000
        times = [position / float(sampling_rate) * 1000.0 for position in positions]

        base = self._base_predictions(document)[piece_index]
        effective = apply_feedback_batch(
            [raw],
            [base],
            context=self._get_correction_context(),
        )[0]
        return {
            "dataset": dataset,
            "path": relative_path,
            "index": piece_index,
            "event_time": str(event_time),
            "display_time": format_time_display(str(event_time)),
            "daynight": time_classifier_display(str(event_time)),
            "metadata": self._piece_metadata(piece),
            "waveform_hash": waveform_digest(raw),
            "waveform": {
                "time_ms": times,
                "raw": raw_values,
                "filtered": filtered_values,
                "original_sample_count": int(raw.size),
            },
            "classification": {
                "label": effective.effective_label,
                "base_label": effective.base_label,
                "confidence": effective.base_confidence,
                "source": effective.source,
                "similarity": effective.correction_similarity,
                "probabilities": dict(zip(CLASS_NAMES, effective.probabilities)),
                "main_model": {
                    "label": effective.base_label,
                    "confidence": effective.base_confidence,
                    "probabilities": dict(
                        zip(CLASS_NAMES, effective.probabilities)
                    ),
                },
                "correction_model": {
                    "label": effective.effective_label,
                    "applied": effective.source != "base",
                    "source": effective.source,
                    "similarity": effective.correction_similarity,
                    "generation": self._get_correction_context().generation,
                },
            },
        }

    def save_feedback(
        self,
        dataset: str,
        relative_path: str,
        piece_index: int,
        corrected_label: str,
    ) -> dict:
        if corrected_label not in CLASS_NAMES:
            raise ValueError(f"label must be one of {CLASS_NAMES}")
        document = self._load_document(dataset, relative_path)
        if piece_index < 0 or piece_index >= len(document.pieces):
            raise IndexError("piece index is out of range")
        event_time, piece = document.pieces[piece_index]
        waveform = np.asarray(piece.get("0", []), dtype=np.uint16)
        prediction = self._base_predictions(document)[piece_index]
        record = self.feedback_store.upsert_feedback(
            waveform=waveform,
            source_name=document.path.name,
            piece_index=piece_index,
            event_time=str(event_time),
            base_model_hash=get_base_model_hash(),
            base_label=prediction.label,
            base_confidence=prediction.confidence,
            probabilities=prediction.probabilities,
            corrected_label=corrected_label,
        )
        self._invalidate_correction_context()
        return self._feedback_record_dict(record)

    def cancel_feedback(self, waveform_hash: str) -> bool:
        cancelled = self.feedback_store.cancel_feedback(waveform_hash)
        if cancelled:
            self._invalidate_correction_context()
        return cancelled

    @staticmethod
    def _feedback_record_dict(record) -> dict:
        return {
            "waveform_hash": record.waveform_hash,
            "source_name": record.source_name,
            "piece_index": record.piece_index,
            "event_time": record.event_time,
            "base_label": record.base_label,
            "base_confidence": record.base_confidence,
            "corrected_label": record.corrected_label,
            "enabled": record.enabled,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "trained_generation": record.trained_generation,
        }

    def list_feedback(self) -> list[dict]:
        return [
            self._feedback_record_dict(record)
            for record in reversed(self.feedback_store.list_records())
        ]

    def correction_training_status(self) -> dict:
        running = bool(
            self._training_thread is not None and self._training_thread.is_alive()
        )
        return {
            "running": running,
            "status": self.feedback_store.get_state("last_training_status")
            or "idle",
            "reason": self.feedback_store.get_state("last_training_reason") or "",
            "time": self.feedback_store.get_state("last_training_time"),
            "generation": int(
                self.feedback_store.get_state("active_generation") or 0
            ),
            "dirty": self.feedback_store.is_dirty(),
            "record_count": self.feedback_store.count_records(),
        }

    def main_training_status(self) -> dict:
        status = {
            "status": "waiting",
            "running": False,
            "reason": "等待每日 22:00 自动训练",
            "time": None,
        }
        path = self.config.main_training_status_path
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    status.update(value)
            except (OSError, ValueError):
                status["status"] = "status_error"
                status["reason"] = "主模型状态文件无法读取"
        schedule_path = self.config.main_model_dir / "schedule.json"
        if schedule_path.is_file():
            try:
                schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
                updated_at = datetime.fromisoformat(schedule["updated_at"])
                recent = (
                    datetime.now(updated_at.tzinfo) - updated_at
                ).total_seconds() < 120
                status["scheduler_active"] = bool(
                    schedule.get("active") and recent
                )
                status["scheduler_mode"] = schedule.get("mode")
                status["scheduler_pid"] = schedule.get("pid")
            except (OSError, ValueError, AttributeError, KeyError, TypeError):
                status["scheduler_active"] = False
        status["model_hash"] = get_base_model_hash()
        status["model_available"] = self.config.main_model_path.is_file()
        return status

    def automation_status(self) -> dict:
        now = datetime.now(CHINA_TIMEZONE)
        return {
            "timezone": "Asia/Shanghai",
            "correction_enabled": self.config.auto_correction_training,
            "correction_schedule": "每逢整点",
            "next_correction_training": next_hour(now).isoformat(),
            "main_schedule": "每天 22:00",
            "next_main_training": next_daily_22(now).isoformat(),
        }

    def training_status(self) -> dict:
        correction = self.correction_training_status()
        return {
            **correction,
            "correction": correction,
            "main": self.main_training_status(),
            "automation": self.automation_status(),
        }

    def start_training(self, reason: str = "Web 端已提交训练") -> dict:
        with self._training_lock:
            if self._training_thread is not None and self._training_thread.is_alive():
                return self.training_status()
            self.feedback_store.set_state("last_training_status", "queued")
            self.feedback_store.set_state("last_training_reason", reason)

            def train():
                with self._inference_lock:
                    run_feedback_training(self.config.feedback_dir)
                self._invalidate_correction_context()

            self._training_thread = Thread(
                target=train, name="ligedit-feedback-training", daemon=True
            )
            self._training_thread.start()
        return self.training_status()

    def import_corrected_pieces(
        self,
        dataset: str,
        relative_path: str,
        piece_indices: list[int],
    ) -> dict:
        """Write manually corrected pieces into label-specific correction data."""
        document = self._load_document(dataset, relative_path)
        requested = sorted({int(index) for index in piece_indices})
        if not requested:
            raise ValueError("piece_indices must not be empty")
        if requested[0] < 0 or requested[-1] >= len(document.pieces):
            raise IndexError("piece index is out of range")

        groups: dict[str, list[int]] = {}
        skipped = []
        waveform_hashes: dict[int, str] = {}
        for index in requested:
            _event_time, piece = document.pieces[index]
            digest = waveform_digest(np.asarray(piece.get("0", [])))
            waveform_hashes[index] = digest
            record = self.feedback_store.get_record(digest)
            if record is None or not record.enabled:
                skipped.append(index)
                continue
            groups.setdefault(record.corrected_label, []).append(index)

        imported = []
        total = len(document.piece_offsets)
        for label, indices in sorted(groups.items()):
            identity = hashlib.sha256(
                (label + "\0" + "\0".join(
                    waveform_hashes[index] for index in indices
                )).encode("ascii")
            ).hexdigest()[:12]
            output_name = _safe_output_name(
                f"{document.path.stem}_corrected_{identity}.lig"
            )
            output_dir = self.config.correction_data_dir / label / "imports"
            distance_interval = None
            if label != "IC":
                intervals = [
                    (int(low), int(high))
                    for low, high in _DISTANCE_RE.findall(
                        document.path.as_posix()
                    )
                    if 0 <= int(low) < int(high) <= 3000
                    and int(low) % 100 == 0
                    and int(high) - int(low) == 100
                ]
                if intervals:
                    distance_interval = intervals[-1]
                    output_dir /= (
                        f"{distance_interval[0]}-{distance_interval[1]}km"
                    )
                else:
                    output_dir /= "unknown-distance"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = (output_dir / output_name).resolve()
            output_path.relative_to(self.config.correction_data_dir.resolve())
            temporary = output_path.with_name(f".{output_path.name}.tmp")
            try:
                SaveLigFile(
                    temporary,
                    document.raw_data,
                    document.header_size,
                    document.piece_offsets,
                    sorted(set(range(total)) - set(indices)),
                )
                os.replace(temporary, output_path)
            finally:
                temporary.unlink(missing_ok=True)
            imported.append({
                "label": label,
                "path": output_path.relative_to(
                    self.config.correction_data_dir
                ).as_posix(),
                "piece_count": len(indices),
                "size": output_path.stat().st_size,
                "main_training_eligible": (
                    label == "IC" or distance_interval is not None
                ),
            })
        return {
            "files": imported,
            "imported_piece_count": sum(
                item["piece_count"] for item in imported
            ),
            "skipped_indices": skipped,
        }

    def export_pieces(
        self,
        dataset: str,
        relative_path: str,
        keep_indices: list[int],
        output_name: str,
    ) -> dict:
        document = self._load_document(dataset, relative_path)
        total = len(document.piece_offsets)
        keep = {int(index) for index in keep_indices}
        if not keep or min(keep) < 0 or max(keep) >= total:
            raise ValueError("keep_indices must select valid pieces")
        deleted = sorted(set(range(total)) - keep)
        output_name = _safe_output_name(output_name)
        output_path = (self.config.exports_dir / output_name).resolve()
        output_path.relative_to(self.config.exports_dir.resolve())
        SaveLigFile(
            output_path,
            document.raw_data,
            document.header_size,
            document.piece_offsets,
            deleted,
        )
        return {
            "name": output_name,
            "piece_count": len(keep),
            "size": output_path.stat().st_size,
        }

    def resolve_export(self, output_name: str) -> Path:
        output_name = _safe_output_name(output_name)
        path = (self.config.exports_dir / output_name).resolve()
        path.relative_to(self.config.exports_dir.resolve())
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def upload_lig(self, filename: str, payload: bytes) -> dict:
        if not payload:
            raise ValueError("empty upload")
        filename = _safe_output_name(filename)
        upload_root = self.config.inbox_dir
        upload_root.mkdir(parents=True, exist_ok=True)
        with self._upload_lock:
            target = (upload_root / filename).resolve()
            target.relative_to(upload_root.resolve())
            if target.exists():
                stem = target.stem
                suffix = target.suffix
                sequence = 2
                while target.exists():
                    target = upload_root / f"{stem}_{sequence}{suffix}"
                    sequence += 1
            temporary = target.with_name(f".{target.name}.uploading")
            temporary.write_bytes(payload)
            try:
                ReadLigFileWithOffsets(temporary)
                os.replace(temporary, target)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        return {
            "dataset": "inbox",
            "path": target.relative_to(upload_root).as_posix(),
            "name": target.name,
            "size": target.stat().st_size,
        }
