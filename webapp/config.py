"""Runtime configuration for the LAN web deployment."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


DATASET_NAMES = ("train", "inbox", "correction")


def _default_desktop() -> Path:
    configured = os.environ.get("LIGEDIT_DESKTOP")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / "Desktop"


@dataclass(frozen=True)
class WebConfig:
    repository_root: Path
    train_data_dir: Path
    correction_data_dir: Path
    feedback_dir: Path
    exports_dir: Path
    host: str = "0.0.0.0"
    port: int = 8088
    max_cached_files: int = 4
    auto_correction_training: bool = True

    @classmethod
    def from_env(cls) -> "WebConfig":
        repository_root = Path(__file__).resolve().parents[1]
        desktop = _default_desktop()
        train_data = Path(
            os.environ.get("LIGEDIT_TRAIN_DATA_DIR", desktop / "train_data")
        ).expanduser()
        correction_data = Path(
            os.environ.get(
                "LIGEDIT_CORRECTION_DATA_DIR", desktop / "correct_data"
            )
        ).expanduser()
        feedback_dir = Path(
            os.environ.get(
                "LIGEDIT_FEEDBACK_DIR", correction_data / ".ligedit"
            )
        ).expanduser()
        exports_dir = Path(
            os.environ.get(
                "LIGEDIT_EXPORT_DIR", correction_data / "exports"
            )
        ).expanduser()
        return cls(
            repository_root=repository_root,
            train_data_dir=train_data,
            correction_data_dir=correction_data,
            feedback_dir=feedback_dir,
            exports_dir=exports_dir,
            host=os.environ.get("LIGEDIT_HOST", "0.0.0.0"),
            port=int(os.environ.get("LIGEDIT_PORT", "8088")),
            max_cached_files=max(
                1, int(os.environ.get("LIGEDIT_MAX_CACHED_FILES", "4"))
            ),
            auto_correction_training=(
                os.environ.get("LIGEDIT_AUTO_CORRECTION_TRAINING", "1").strip()
                not in {"0", "false", "False", "no", "off"}
            ),
        )

    @property
    def main_model_dir(self) -> Path:
        return self.feedback_dir / "main_model"

    @property
    def inbox_dir(self) -> Path:
        """Temporary uploads awaiting explicit manual inclusion."""
        return self.feedback_dir / "inbox"

    @property
    def main_model_path(self) -> Path:
        return self.main_model_dir / "current.onnx"

    @property
    def main_model_metadata_path(self) -> Path:
        return self.main_model_dir / "current.json"

    @property
    def main_training_status_path(self) -> Path:
        return self.main_model_dir / "status.json"

    def ensure_directories(self) -> None:
        if not self.train_data_dir.is_dir():
            raise FileNotFoundError(
                f"training data directory does not exist: {self.train_data_dir}"
            )
        self.correction_data_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.main_model_dir.mkdir(parents=True, exist_ok=True)

    def dataset_root(self, dataset: str) -> Path:
        if dataset == "train":
            return self.train_data_dir
        if dataset == "inbox":
            return self.inbox_dir
        if dataset == "correction":
            return self.correction_data_dir
        raise KeyError(f"unknown dataset: {dataset}")
