import os

from tools.train_main_model import build_combined_dataset


def test_combined_dataset_uses_labelled_hardlinks(tmp_path):
    train = tmp_path / "train_data"
    correction = tmp_path / "correct_data"
    feedback = correction / ".ligedit"
    (train / "IC").mkdir(parents=True)
    (correction / "IC").mkdir(parents=True)
    (train / "IC" / "train.lig").write_bytes(b"train")
    (correction / "IC" / "correct.lig").write_bytes(b"correct")
    view = feedback / "main_model" / "work" / "dataset"

    summary = build_combined_dataset(train, correction, feedback, view)

    assert summary == {
        "train_files": 1,
        "correction_files": 1,
        "feedback_pieces": 0,
        "skipped_feedback": 0,
    }
    train_link = view / "IC" / "primary" / "train.lig"
    correction_link = view / "IC" / "correction" / "correct.lig"
    assert train_link.read_bytes() == b"train"
    assert correction_link.read_bytes() == b"correct"
    if os.name == "nt":
        assert train_link.stat().st_ino == (train / "IC" / "train.lig").stat().st_ino
