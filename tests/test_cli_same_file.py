"""An in-place conversion would lose anything the writer cannot preserve."""

import os

import pytest

from meshport.__main__ import main


@pytest.mark.parametrize("alias", ["same path", "hard link", "symlink"])
def test_cli_rejects_input_as_output(tmp_path, capsys, alias):
    src = tmp_path / "in.obj"
    original = b"# user-authored comment\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    src.write_bytes(original)
    dst = src
    if alias != "same path":
        dst = tmp_path / "alias.obj"
        try:
            if alias == "hard link":
                os.link(src, dst)
            else:
                dst.symlink_to(src)
        except (NotImplementedError, OSError) as exc:
            pytest.skip(f"{alias} unavailable: {exc}")

    assert main([str(src), str(dst)]) == 1
    assert "input and output are the same file" in capsys.readouterr().err
    assert src.read_bytes() == original


def test_cli_converts_to_a_different_file(tmp_path):
    src = tmp_path / "in.obj"
    dst = tmp_path / "out.obj"
    original = b"# user-authored comment\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    src.write_bytes(original)

    assert main([str(src), str(dst)]) == 0
    assert src.read_bytes() == original
    assert dst.is_file()
