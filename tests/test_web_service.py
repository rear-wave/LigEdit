from pathlib import Path
import struct

import numpy as np
import pytest

from classify_module import BasePrediction, PredictionResult
from webapp.config import WebConfig
from webapp.service import LigDocument, LigEditService, _decimate


def _config(tmp_path):
    train = tmp_path / "train_data"
    correction = tmp_path / "correct_data"
    train.mkdir()
    correction.mkdir()
    return WebConfig(
        repository_root=tmp_path,
        train_data_dir=train,
        correction_data_dir=correction,
        feedback_dir=correction / ".ligedit",
        exports_dir=correction / "exports",
        max_cached_files=2,
    )


def _document(path):
    waveforms = [
        np.arange(32, dtype=np.uint16),
        np.arange(32, dtype=np.uint16) + 7,
    ]
    pieces = [
        (
            f"16010100000{index}.0000000",
            {
                "0": waveform,
                "m_samplingRate": 5_000_000.0,
                "m_numOfData": len(waveform),
                "m_numOfChannel": 1,
                "m_stationID": 1,
            },
        )
        for index, waveform in enumerate(waveforms)
    ]
    raw = bytearray(16) + b"aaa" + b"bbb"
    return LigDocument(
        path=path,
        mtime_ns=1,
        header={"version": 1001, "NumOfPiece": 2},
        pieces=pieces,
        raw_data=bytes(raw),
        piece_offsets=[(16, 19), (19, 22)],
        header_size=16,
        base_predictions=[
            BasePrediction(
                "NNBE",
                0.8,
                (0.03, 0.05, 0.8, 0.07, 0.05),
                np.array([1.0, float(index)], dtype=np.float32),
            )
            for index in range(2)
        ],
    )


def _empty_lig_payload():
    header = struct.pack(
        "<iiIIIIii", 1001, 0, 1, 1, 0, 0, 1, 1
    )
    gps_time = struct.pack(
        "<bb2x6i4xd", 1, 1, 2026, 7, 20, 12, 0, 0, 0.0
    )
    return header + gps_time * 2


def test_file_listing_is_paginated_and_confined_to_dataset(tmp_path):
    config = _config(tmp_path)
    (config.train_data_dir / "IC").mkdir()
    (config.train_data_dir / "IC" / "a.lig").write_bytes(b"one")
    (config.train_data_dir / "IC" / "b.lig").write_bytes(b"two")
    service = LigEditService(config)

    page = service.list_files("train", query="IC/", offset=0, limit=1)
    assert page["total"] == 2
    assert len(page["files"]) == 1
    assert page["files"][0]["path"].startswith("IC/")
    with pytest.raises(PermissionError):
        service._resolve_dataset_file("train", "../outside.lig")


def test_close_document_releases_cached_file(tmp_path):
    config = _config(tmp_path)
    source = config.train_data_dir / "sample.lig"
    source.touch()
    service = LigEditService(config)
    service._cache[source.resolve()] = _document(source.resolve())

    assert service.close_document("train", "sample.lig") is True
    assert source.resolve() not in service._cache
    assert service.close_document("train", "sample.lig") is False


def test_upload_stays_in_inbox_until_explicitly_added(tmp_path):
    config = _config(tmp_path)
    service = LigEditService(config)

    first = service.upload_lig("external.lig", _empty_lig_payload())
    second = service.upload_lig("external.lig", _empty_lig_payload())

    assert first["dataset"] == "inbox"
    assert first["path"] == "external.lig"
    assert second["path"] == "external_2.lig"
    assert service.list_files("inbox")["total"] == 2
    assert service.list_files("correction")["total"] == 0
    assert (config.inbox_dir / "external.lig").is_file()


def test_feedback_uses_external_correction_database(tmp_path, monkeypatch):
    config = _config(tmp_path)
    source = config.train_data_dir / "sample.lig"
    source.touch()
    service = LigEditService(config)
    document = _document(source)
    monkeypatch.setattr(service, "_load_document", lambda *_args: document)
    monkeypatch.setattr("webapp.service.get_base_model_hash", lambda: "base-a")

    result = service.save_feedback("train", "sample.lig", 0, "IC")

    assert result["corrected_label"] == "IC"
    assert result["base_label"] == "NNBE"
    assert (config.feedback_dir / "feedback.sqlite3").is_file()
    assert service.training_status()["record_count"] == 1


def test_piece_summary_exposes_main_and_correction_results(tmp_path, monkeypatch):
    config = _config(tmp_path)
    source = config.train_data_dir / "sample.lig"
    source.touch()
    service = LigEditService(config)
    document = _document(source)
    prediction = PredictionResult(
        base_label="NNBE",
        base_confidence=0.8,
        probabilities=(0.03, 0.05, 0.8, 0.07, 0.05),
        feature=np.array([1.0, 0.0], dtype=np.float32),
        effective_label="IC",
        source="adapter",
        correction_similarity=0.94,
    )
    monkeypatch.setattr(service, "_load_document", lambda *_args: document)
    monkeypatch.setattr(
        service, "_effective_predictions", lambda _document: [prediction, prediction]
    )

    classification = service.list_pieces("train", "sample.lig")["pieces"][0][
        "classification"
    ]
    assert classification["main_model"]["label"] == "NNBE"
    assert classification["correction_model"] == {
        "label": "IC",
        "applied": True,
        "source": "adapter",
        "similarity": 0.94,
    }


def test_manually_corrected_pieces_import_by_corrected_label(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    source = config.train_data_dir / "sample.lig"
    source.touch()
    service = LigEditService(config)
    document = _document(source)
    monkeypatch.setattr(service, "_load_document", lambda *_args: document)
    for index, label in ((0, "IC"), (1, "PCG")):
        waveform = document.pieces[index][1]["0"]
        service.feedback_store.upsert_feedback(
            waveform,
            source.name,
            index,
            document.pieces[index][0],
            "base-a",
            "NNBE",
            0.8,
            (0.03, 0.05, 0.8, 0.07, 0.05),
            label,
        )

    result = service.import_corrected_pieces(
        "train", "sample.lig", [0, 1]
    )

    assert result["imported_piece_count"] == 2
    assert result["skipped_indices"] == []
    assert {item["label"] for item in result["files"]} == {"IC", "PCG"}
    eligibility = {
        item["label"]: item["main_training_eligible"]
        for item in result["files"]
    }
    assert eligibility == {"IC": True, "PCG": False}
    for item in result["files"]:
        output = config.correction_data_dir / item["path"]
        assert output.is_file()
        assert int.from_bytes(output.read_bytes()[4:8], "little", signed=True) == 1


def test_correction_import_skips_unreviewed_piece(tmp_path, monkeypatch):
    config = _config(tmp_path)
    source = config.train_data_dir / "sample.lig"
    source.touch()
    service = LigEditService(config)
    monkeypatch.setattr(service, "_load_document", lambda *_args: _document(source))

    result = service.import_corrected_pieces("train", "sample.lig", [0])

    assert result["files"] == []
    assert result["skipped_indices"] == [0]


def test_export_keeps_selected_pieces_under_external_export_dir(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    source = config.train_data_dir / "sample.lig"
    source.touch()
    service = LigEditService(config)
    document = _document(source)
    monkeypatch.setattr(service, "_load_document", lambda *_args: document)

    result = service.export_pieces(
        "train", "sample.lig", [1], "selected.lig"
    )

    output = config.exports_dir / "selected.lig"
    assert result["piece_count"] == 1
    assert output.read_bytes()[16:] == b"bbb"
    assert int.from_bytes(output.read_bytes()[4:8], "little", signed=True) == 1


def test_envelope_decimation_keeps_peak_and_requested_bound():
    values = np.zeros(10_000)
    values[5432] = 99
    positions, samples = _decimate(values, 400)
    assert len(samples) <= 400
    assert 5432 in positions
    assert 99 in samples


def test_fastapi_factory_registers_api_and_static_routes(tmp_path):
    from webapp.app import create_app

    application = create_app(_config(tmp_path))
    paths = {route.path for route in application.routes}
    assert "/api/health" in paths
    assert "/api/feedback" in paths
    assert "/api/training" in paths
    assert "/api/correction-imports" in paths
    assert "/api/files/{dataset}/{file_path:path}/session" in paths
    assert "/api/files/{dataset}/{file_path:path}/piece/{piece_index}" in paths
    assert "/api/uploads" in paths
