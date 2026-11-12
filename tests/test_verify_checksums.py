"""checks/verify_checksums.py must fail whenever it cannot check exactly the expected files.

Regression for 2026-11-12: a manifest written with one space between hash and name was
rejected by `shasum -c`, the failure was hidden by a pipe, and nothing was checked.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))

from verify_checksums import ChecksumError, main, verify  # noqa: E402


def make_files(tmp_path, count):
    lines = []
    for index in range(count):
        name = f"file{index}.bin"
        data = f"payload {index}".encode()
        (tmp_path / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    return lines


def write_manifest(tmp_path, lines):
    manifest = tmp_path / "manifest.sha256"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def test_valid_manifest_returns_the_count(tmp_path):
    manifest = write_manifest(tmp_path, make_files(tmp_path, 3))
    assert verify(manifest, tmp_path, 3) == 3


def test_binary_mode_marker_is_accepted(tmp_path):
    lines = make_files(tmp_path, 1)
    sha, name = lines[0].split("  ")
    manifest = write_manifest(tmp_path, [f"{sha} *{name}"])
    assert verify(manifest, tmp_path, 1) == 1


def test_empty_manifest_fails(tmp_path):
    manifest = tmp_path / "manifest.sha256"
    manifest.write_text("", encoding="utf-8")
    with pytest.raises(ChecksumError, match="no entries"):
        verify(manifest, tmp_path, 4)


def test_blank_lines_only_fails(tmp_path):
    manifest = write_manifest(tmp_path, ["", "   ", ""])
    with pytest.raises(ChecksumError, match="no entries"):
        verify(manifest, tmp_path, 4)


def test_single_space_manifest_fails(tmp_path):
    # The exact format that silently checked nothing on 2026-11-12.
    lines = make_files(tmp_path, 2)
    single = []
    for line in lines:
        single.append(line.replace("  ", " ", 1))
    manifest = write_manifest(tmp_path, single)
    with pytest.raises(ChecksumError, match="not '<sha256>  <name>'"):
        verify(manifest, tmp_path, 2)


def test_name_first_manifest_fails(tmp_path):
    lines = make_files(tmp_path, 1)
    sha, name = lines[0].split("  ")
    manifest = write_manifest(tmp_path, [f"{name}  {sha}"])
    with pytest.raises(ChecksumError):
        verify(manifest, tmp_path, 1)


def test_fewer_entries_than_expected_fails(tmp_path):
    manifest = write_manifest(tmp_path, make_files(tmp_path, 3))
    with pytest.raises(ChecksumError, match="3 entries, expected 4"):
        verify(manifest, tmp_path, 4)


def test_more_entries_than_expected_fails(tmp_path):
    manifest = write_manifest(tmp_path, make_files(tmp_path, 3))
    with pytest.raises(ChecksumError, match="3 entries, expected 2"):
        verify(manifest, tmp_path, 2)


def test_zero_expected_fails(tmp_path):
    manifest = write_manifest(tmp_path, make_files(tmp_path, 1))
    with pytest.raises(ChecksumError, match="at least 1"):
        verify(manifest, tmp_path, 0)


def test_missing_file_fails(tmp_path):
    lines = make_files(tmp_path, 2)
    manifest = write_manifest(tmp_path, lines)
    (tmp_path / "file1.bin").unlink()
    with pytest.raises(ChecksumError, match="checked 1 of 2; missing: file1.bin"):
        verify(manifest, tmp_path, 2)


def test_changed_file_fails(tmp_path):
    lines = make_files(tmp_path, 2)
    manifest = write_manifest(tmp_path, lines)
    (tmp_path / "file0.bin").write_bytes(b"corrupted")
    with pytest.raises(ChecksumError, match="mismatch: file0.bin"):
        verify(manifest, tmp_path, 2)


def test_duplicate_entry_fails(tmp_path):
    lines = make_files(tmp_path, 1)
    manifest = write_manifest(tmp_path, [lines[0], lines[0]])
    with pytest.raises(ChecksumError, match="duplicate"):
        verify(manifest, tmp_path, 2)


def test_cli_exit_codes_survive_a_pipe(tmp_path):
    # The command-line exit code is what a shell chain sees; a failing check must exit nonzero.
    good = write_manifest(tmp_path, make_files(tmp_path, 2))
    assert main([str(good), str(tmp_path), "--expected", "2"]) == 0
    empty = tmp_path / "empty.sha256"
    empty.write_text("", encoding="utf-8")
    assert main([str(empty), str(tmp_path), "--expected", "2"]) == 1
    script = ROOT / "checks" / "verify_checksums.py"
    result = subprocess.run([sys.executable, str(script), str(empty), str(tmp_path), "--expected", "2"],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "checked 0 of 2" in result.stdout
