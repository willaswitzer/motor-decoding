"""Verify files against a sha256 manifest, counting what was checked.

Manifest format (as written by `shasum -a 256`): one line per file,
    <64 lowercase hex>  <file name>        (two spaces; or space + '*' for binary mode)
Blank lines are ignored. Any other line is a format error.

Standing rule (Willa, 2026-11-12): a verification step states how many items it
checked and fails if that number is zero or differs from the expected count. A
misformatted manifest must fail, never pass by checking nothing.

Usage:
    python checks/verify_checksums.py MANIFEST ROOT --expected N
Exit code 0 only if exactly N files were listed, all exist under ROOT, and all match.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

LINE = re.compile(r"^([0-9a-f]{64})(  | \*)(\S.*)$")


class ChecksumError(Exception):
    pass


def read_manifest(manifest_path):
    """Return a list of (sha256, name). Raise ChecksumError on any malformed line."""
    entries = []
    text = Path(manifest_path).read_text(encoding="utf-8")
    line_number = 0
    for raw in text.splitlines():
        line_number = line_number + 1
        if raw.strip() == "":
            continue
        match = LINE.match(raw)
        if match is None:
            raise ChecksumError(f"{manifest_path}:{line_number}: not '<sha256>  <name>': {raw!r}")
        entries.append((match.group(1), match.group(3)))
    return entries


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify(manifest_path, root, expected_count):
    """Check every manifest entry under root. Return the number checked; raise on any failure."""
    if expected_count < 1:
        raise ChecksumError(f"expected count must be at least 1, got {expected_count}")
    entries = read_manifest(manifest_path)
    if len(entries) == 0:
        raise ChecksumError(f"{manifest_path}: no entries (checked 0 of {expected_count})")
    if len(entries) != expected_count:
        raise ChecksumError(f"{manifest_path}: {len(entries)} entries, expected {expected_count}")
    names = set()
    for sha, name in entries:
        if name in names:
            raise ChecksumError(f"{manifest_path}: duplicate entry {name}")
        names.add(name)
    checked = 0
    problems = []
    for sha, name in entries:
        path = Path(root) / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        actual = sha256_of(path)
        if actual != sha:
            problems.append(f"mismatch: {name} (got {actual}, expected {sha})")
            continue
        checked = checked + 1
    if problems:
        raise ChecksumError(f"checked {checked} of {expected_count}; " + "; ".join(problems))
    if checked != expected_count:
        raise ChecksumError(f"checked {checked} of {expected_count}")
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest")
    parser.add_argument("root")
    parser.add_argument("--expected", type=int, required=True, help="number of files the manifest must list")
    args = parser.parse_args(argv)
    try:
        checked = verify(args.manifest, args.root, args.expected)
    except ChecksumError as error:
        print(f"FAIL: {error}")
        return 1
    print(f"OK: checked {checked} of {args.expected} files, all match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
