"""Content-verified geometry receipts and a single-writer sample journal.

Journal records retain append order, including duplicates. The manifest owner
must validate sample identities and commit its canonical manifest durably before
calling ``clear``. A newline is the journal record's commit boundary; a restart
may discard only the final unterminated line.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import BinaryIO, Mapping, Sequence


_Path = str | os.PathLike[str]


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sync_parent_directories(artifacts: Sequence[str]) -> None:
    """Durably persist all artifact ancestor entries, deepest first.

    Every call walks the current normalized paths through the filesystem root.
    No timestamp shortcut or cross-call cache can hide newly created ancestors.
    Directory failures propagate so callers must not publish readiness or append
    a completed sample until this function has returned successfully.
    """
    directories = {
        parent
        for artifact in artifacts
        for parent in Path(artifact).resolve().parents
    }
    for directory in sorted(
        directories, key=lambda path: (-len(path.parts), str(path)),
    ):
        _sync_directory(directory)


def _make_parent(path: Path) -> None:
    missing = []
    parent = path.parent
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    for directory in reversed(missing):
        _sync_directory(directory.parent)


def _artifact_paths(receipt_path: Path, artifacts: Sequence[str]) -> list[str]:
    receipt = str(receipt_path.resolve())
    paths = sorted({str(Path(path).resolve()) for path in artifacts})
    if receipt in paths:
        raise ValueError("A geometry receipt cannot be one of its own artifacts")
    return paths


def _file_digest(path: str, *, durable: bool = False) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
        if durable:
            os.fsync(stream.fileno())
    return digest.hexdigest()


def geometry_is_ready(
    receipt_path: _Path, *, identity: Mapping, artifacts: Sequence[str],
) -> bool:
    """Verify canonical identity, the exact normalized file set, and every byte.

    Relative artifacts are relative to the current working directory, just as
    when opening them normally. Aliases and duplicate paths normalize to one
    absolute real path. Missing, malformed, or stale receipts are never ready.
    """
    try:
        path = Path(receipt_path)
        required = _artifact_paths(path, artifacts)
        expected_identity = _canonical_json(dict(identity))
        with path.open("rb") as stream:
            receipt = json.load(stream)
        if not isinstance(receipt, dict) or set(receipt) != {
            "version", "identity", "artifacts",
        }:
            return False
        if type(receipt["version"]) is not int or receipt["version"] != 1:
            return False
        if _canonical_json(receipt["identity"]) != expected_identity:
            return False
        hashes = receipt["artifacts"]
        if not isinstance(hashes, dict) or set(hashes) != set(required):
            return False
        return all(_file_digest(name) == hashes[name] for name in required)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError, RuntimeError):
        return False


def commit_geometry(
    receipt_path: _Path, *, identity: Mapping, artifacts: Sequence[str],
) -> None:
    """Atomically publish a durable receipt only after hashing all inputs.

    Artifact bytes and their directory entries are synced before publication.
    Failures propagate, leaving any previous receipt untouched until replace.
    The caller must not mutate the inputs during or after this operation.
    """
    path = Path(receipt_path)
    required = _artifact_paths(path, artifacts)
    canonical_identity = json.loads(_canonical_json(dict(identity)))
    hashes = {name: _file_digest(name, durable=True) for name in required}
    sync_parent_directories(required)
    payload = _canonical_json({
        "version": 1, "identity": canonical_identity, "artifacts": hashes,
    }) + b"\n"
    _make_parent(path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _journal_line(record: Mapping) -> bytes:
    payload = _canonical_json(dict(record))
    checksum = hashlib.sha256(payload).hexdigest().encode("ascii")
    return b'{"record":' + payload + b',"sha256":"' + checksum + b'"}\n'


def _journal_signature(stream: BinaryIO) -> tuple[int, int, int, int, int]:
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class SampleJournal:
    """Checksummed, fsynced append-only records for one generation writer.

    ``read`` always verifies every committed record. ``append`` verifies an
    existing journal on first use and whenever its file signature changes,
    avoiding a quadratic rescan while this instance remains its sole writer.
    A corrupt committed record raises ``ValueError`` without modifying the file.
    """

    def __init__(self, path: _Path):
        self.path = Path(path)
        self._validated_signature: tuple[int, int, int, int, int] | None = None

    def _scan(self, stream: BinaryIO, *, collect: bool) -> list[dict]:
        stream.seek(0)
        records = []
        line_number = 0
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            line_number += 1
            if not line.endswith(b"\n"):
                stream.seek(offset)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                envelope = json.loads(line)
                if not isinstance(envelope, dict) or set(envelope) != {"record", "sha256"}:
                    raise ValueError("invalid record envelope")
                record = envelope["record"]
                if not isinstance(record, dict) or _journal_line(record) != line:
                    raise ValueError("record checksum or encoding mismatch")
            except (ValueError, TypeError, OverflowError, RecursionError) as error:
                raise ValueError(
                    f"Corrupt committed sample journal record {line_number} in {self.path}"
                ) from error
            if collect:
                records.append(record)
        self._validated_signature = _journal_signature(stream)
        return records

    def read(self) -> list[dict]:
        """Load committed records, durably removing only an unterminated tail."""
        try:
            stream = self.path.open("r+b")
        except FileNotFoundError:
            self._validated_signature = None
            return []
        with stream:
            return self._scan(stream, collect=True)

    def append(self, record: Mapping) -> None:
        """Return only after this complete checksummed record has been fsynced."""
        line = _journal_line(record)
        _make_parent(self.path)
        with self.path.open("a+b") as stream:
            if _journal_signature(stream) != self._validated_signature:
                self._scan(stream, collect=False)
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
            _sync_directory(self.path.parent)
            self._validated_signature = _journal_signature(stream)

    def clear(self) -> None:
        """Remove the journal AFTER the caller's durable canonical manifest commit."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        else:
            _sync_directory(self.path.parent)
        self._validated_signature = None
