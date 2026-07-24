import struct

import lig_editor


def test_save_lig_file_removes_marked_piece(tmp_path):
    header = bytearray(b"LIG0" + struct.pack("<i", 2))
    first_piece = b"first"
    second_piece = b"second"
    raw_data = bytes(header) + first_piece + second_piece
    offsets = [
        (len(header), len(header) + len(first_piece)),
        (len(header) + len(first_piece), len(raw_data)),
    ]
    output = tmp_path / "saved.lig"

    lig_editor.SaveLigFile(output, raw_data, len(header), offsets, {0})

    saved = output.read_bytes()
    assert struct.unpack_from("<i", saved, 4)[0] == 1
    assert saved[len(header):] == second_piece


def test_merge_lig_files_sorts_pieces_by_time(tmp_path, monkeypatch):
    header = bytearray(b"LIG0" + struct.pack("<i", 1))
    inputs = {
        "late.lig": (
            {"num": 1},
            [("240101020000", {})],
            bytes(header) + b"late",
            [(len(header), len(header) + 4)],
            len(header),
        ),
        "early.lig": (
            {"num": 1},
            [("240101010000", {})],
            bytes(header) + b"early",
            [(len(header), len(header) + 5)],
            len(header),
        ),
    }
    monkeypatch.setattr(
        lig_editor,
        "ReadLigFileWithOffsets",
        lambda path: inputs[str(path)],
    )
    output = tmp_path / "merged.lig"

    count = lig_editor.MergeLigFiles(
        ["late.lig", "early.lig"],
        output,
    )

    merged = output.read_bytes()
    assert count == 2
    assert struct.unpack_from("<i", merged, 4)[0] == 2
    assert merged[len(header):] == b"earlylate"
