from __future__ import annotations

from collections.abc import Callable, Sequence
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time
from typing import Any, TypeVar

from ._core import (
    FailureDbEntry,
    FailureOrigin,
    sanitize_test_id as _core_sanitize_test_id,
)

T = TypeVar("T")

ROOT_MARKERS: tuple[str, ...] = (
    ".git",
    "Cargo.toml",
    "package.json",
    "Package.swift",
    "pyproject.toml",
)

_LOCK_ATTEMPTS = 500
_MARKER_RE = re.compile(r"^([0-9a-f]+)-(\d+)-[0-9a-f]{16}$")


def detect_workspace_root(start_dir: str | os.PathLike[str] | None = None) -> Path:
    start = Path.cwd().resolve() if start_dir is None else Path(start_dir).resolve()
    cur = start
    while True:
        for marker in ROOT_MARKERS:
            if (cur / marker).exists():
                return cur
        parent = cur.parent
        if parent == cur:
            return start
        cur = parent


def resolve_failure_dir(
    override_dir: str | os.PathLike[str] | None = None,
    env_dir: str | None = None,
) -> Path | None:
    for raw in (env_dir, override_dir):
        if raw is None:
            continue
        trimmed = os.fspath(raw).strip()
        if not trimmed:
            continue
        if trimmed.lower() == "none":
            return None
        return Path(trimmed).resolve()
    return detect_workspace_root() / ".tear-failures"


def sanitize_test_id(test_id: str) -> str:
    return _core_sanitize_test_id(test_id) + ".jsonl"


def _warn_io(action: str, path: Path, err: BaseException) -> None:
    sys.stderr.write(f"tear: could not {action} {path}: {err}\n")


def _scope_sort_key(value: str | None) -> tuple[int, str]:
    if value is None:
        return (0, "")
    return (1, value)


def _entry_sort_key(entry: FailureDbEntry) -> tuple[Any, ...]:
    return (
        entry.origin.property,
        entry.origin.operator,
        entry.origin.verdict,
        entry.test_id,
        _scope_sort_key(entry.test_file),
        _scope_sort_key(entry.describe_path),
    )


def _parse_entry(parsed: Any) -> FailureDbEntry | None:
    if not isinstance(parsed, dict):
        return None
    if parsed.get("v") != 1:
        return None
    test_id = parsed.get("testId")
    token = parsed.get("token")
    flaky = parsed.get("flaky")
    recorded_at = parsed.get("recordedAt")
    origin = parsed.get("origin")
    test_file = parsed.get("testFile")
    describe_path = parsed.get("describePath")
    if not (
        isinstance(test_id, str)
        and isinstance(token, str)
        and isinstance(flaky, bool)
        and isinstance(recorded_at, str)
        and isinstance(origin, dict)
        and (test_file is None or isinstance(test_file, str))
        and (describe_path is None or isinstance(describe_path, str))
    ):
        return None
    prop = origin.get("property")
    op = origin.get("operator")
    verdict = origin.get("verdict")
    if not (isinstance(prop, str) and isinstance(op, str) and isinstance(verdict, str)):
        return None
    return FailureDbEntry(
        test_id=test_id,
        origin=FailureOrigin(property=prop, operator=op, verdict=verdict),
        token=token,
        flaky=flaky,
        recorded_at=recorded_at,
        v=1,
        test_file=test_file,
        describe_path=describe_path,
    )


def _read_entries(path: Path) -> list[FailureDbEntry]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    entries: list[FailureDbEntry] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        entry = _parse_entry(parsed)
        if entry is not None:
            entries.append(entry)
    return entries


def _is_sharing_violation(err: OSError) -> bool:
    return err.errno in (errno.EBUSY, errno.EPERM, errno.EACCES)


def _remove_empty_lock(lock: Path) -> None:
    try:
        lock.rmdir()
    except OSError as err:
        if err.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            raise


def _reap_failure_lock(lock: Path, host_hash: str) -> None:
    try:
        names = os.listdir(lock)
        if not names:
            _remove_empty_lock(lock)
            return
        if len(names) != 1:
            return
        marker = names[0]
        match = _MARKER_RE.match(marker)
        if match is None or match.group(1) not in (host_hash[:16], host_hash):
            return
        pid = int(match.group(2))
        if pid <= 0:
            return
        try:
            os.kill(pid, 0)
            return
        except ProcessLookupError:
            pass
        except PermissionError:
            return
        (lock / marker).unlink()
        _remove_empty_lock(lock)
    except OSError as err:
        if err.errno != errno.ENOENT and not _is_sharing_violation(err):
            raise


def _with_failure_lock(path: Path, work: Callable[[], T]) -> T:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(f"{path}.lock")
    host_hash = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()
    nonce = os.urandom(8).hex()
    marker = f"{host_hash[:16]}-{os.getpid()}-{nonce}"
    staged = lock.parent / f".lock-{os.getpid()}-{nonce}"
    staged.mkdir()
    acquired = False
    try:
        (staged / marker).write_text("", encoding="utf-8")
        for _ in range(_LOCK_ATTEMPTS):
            try:
                os.rename(staged, lock)
                acquired = True
                break
            except OSError as err:
                if err.errno not in (errno.EEXIST, errno.ENOTEMPTY) and not _is_sharing_violation(err):
                    raise
            _reap_failure_lock(lock, host_hash)
            time.sleep(0.01)
        if not acquired:
            raise TimeoutError(
                f"timed out waiting for lock {lock} (another worker may be saving failures)"
            )
        return work()
    finally:
        if acquired:
            try:
                (lock / marker).unlink(missing_ok=True)
                _remove_empty_lock(lock)
            except OSError as err:
                _warn_io("release saved-failure lock at", lock, err)
        else:
            shutil.rmtree(staged, ignore_errors=True)


class FailureFile:
    def __init__(
        self, test_id: str, directory: str | os.PathLike[str] | None
    ) -> None:
        self.path: Path | None = (
            None if directory is None else Path(directory) / sanitize_test_id(test_id)
        )

    def load(self) -> list[FailureDbEntry] | None:
        if self.path is None:
            return None
        try:
            return _read_entries(self.path)
        except OSError as err:
            _warn_io("read saved failures from", self.path, err)
            return []

    def update(
        self, change: Callable[[list[FailureDbEntry]], Sequence[FailureDbEntry]]
    ) -> str | None:
        if self.path is None:
            return None
        try:
            return _with_failure_lock(
                self.path, lambda: self.save(change(_read_entries(self.path)))
            )
        except (OSError, TimeoutError) as err:
            _warn_io("update saved failures at", self.path, err)
            return None

    def save(self, entries: Sequence[FailureDbEntry]) -> str | None:
        if self.path is None:
            return None
        if not entries:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError as err:
                _warn_io("remove saved failures at", self.path, err)
                return None
            return str(self.path)

        sorted_entries = sorted(entries, key=_entry_sort_key)
        lines: list[str] = []
        for entry in sorted_entries:
            payload: dict[str, Any] = {
                "v": 1,
                "testId": entry.test_id,
                "origin": {
                    "property": entry.origin.property,
                    "operator": entry.origin.operator,
                    "verdict": entry.origin.verdict,
                },
                "token": entry.token,
                "flaky": entry.flaky,
                "recordedAt": entry.recorded_at,
            }
            if entry.test_file is not None:
                payload["testFile"] = entry.test_file
            if entry.describe_path is not None:
                payload["describePath"] = entry.describe_path
            lines.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

        tmp_path = Path(f"{self.path}.tmp-{os.getpid()}-{os.urandom(6).hex()}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(tmp_path, self.path)
        except OSError as err:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            _warn_io("save failures to", self.path, err)
            return None
        return str(self.path)
