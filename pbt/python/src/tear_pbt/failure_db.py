from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import sys
import threading
import time
from typing import Any, TypeVar

from ._core import (
    CoreError,
    FailureDbEntry,
    FailureOrigin,
    TokenDecodeError,
    rank_of,
    sanitize_test_id as _core_sanitize_test_id,
    token_decode,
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

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _thread_lock_for(path: Path) -> threading.Lock:
    key = os.path.abspath(os.fspath(path))
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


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


@dataclass(frozen=True, slots=True)
class _SavedRow:
    entry: FailureDbEntry
    has_test_file: bool
    raw_line: str | None = None


def _row_sort_key(row: _SavedRow) -> tuple[Any, ...]:
    entry = row.entry
    if not row.has_test_file:
        file_key = (0, "")
    elif entry.test_file is None:
        file_key = (1, "")
    else:
        file_key = (2, entry.test_file)
    desc_key = (0, "") if entry.describe_path is None else (1, entry.describe_path)
    return (
        entry.origin.property,
        entry.origin.operator,
        entry.origin.verdict,
        entry.test_id,
        file_key,
        desc_key,
    )


def _parse_row(parsed: Any, raw_line: str) -> _SavedRow | None:
    if not isinstance(parsed, dict):
        return None
    if parsed.get("v") != 1:
        return None
    test_id = parsed.get("testId")
    token = parsed.get("token")
    flaky = parsed.get("flaky")
    recorded_at = parsed.get("recordedAt")
    origin = parsed.get("origin")
    has_test_file = "testFile" in parsed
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
    return _SavedRow(
        entry=FailureDbEntry(
            test_id=test_id,
            origin=FailureOrigin(property=prop, operator=op, verdict=verdict),
            token=token,
            flaky=flaky,
            recorded_at=recorded_at,
            v=1,
            test_file=test_file,
            describe_path=describe_path,
        ),
        has_test_file=has_test_file,
        raw_line=raw_line,
    )


def _serialize_row(row: _SavedRow) -> str:
    if row.raw_line is not None:
        return row.raw_line
    entry = row.entry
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
    if row.has_test_file or entry.test_file is not None:
        payload["testFile"] = entry.test_file
    if entry.describe_path is not None:
        payload["describePath"] = entry.describe_path
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _read_rows(path: Path) -> list[_SavedRow]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    rows: list[_SavedRow] = []
    # Split strictly on LF so Unicode line separators (e.g. U+2028) inside JSON strings stay intact,
    # and decode each line individually so one corrupt UTF-8 line never blocks valid rows.
    for chunk in raw.split(b"\n"):
        if chunk.endswith(b"\r"):
            chunk = chunk[:-1]
        if not chunk:
            continue
        try:
            text_line = chunk.decode("utf-8")
        except UnicodeDecodeError:
            continue
        stripped = text_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        row = _parse_row(parsed, text_line)
        if row is not None:
            rows.append(row)
    return rows


def _is_sharing_violation(err: OSError) -> bool:
    return err.errno in (errno.EBUSY, errno.EPERM, errno.EACCES)


def _remove_empty_lock(lock: Path) -> None:
    try:
        lock.rmdir()
    except OSError as err:
        if err.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            raise


def _retry_sharing_violation(work: Callable[[], None]) -> None:
    for attempt in range(1, _LOCK_ATTEMPTS + 1):
        try:
            work()
            return
        except OSError as err:
            if attempt >= _LOCK_ATTEMPTS or not _is_sharing_violation(err):
                raise
            time.sleep(0.01)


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
        except OSError as err:
            if err.errno != errno.ESRCH:
                return
        (lock / marker).unlink()
        _remove_empty_lock(lock)
    except OSError as err:
        if err.errno != errno.ENOENT and not _is_sharing_violation(err):
            raise


def _with_dir_lock(path: Path, work: Callable[[], T]) -> T:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(f"{path}.lock")
    host_hash = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()
    nonce = secrets.token_hex(8)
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
                _retry_sharing_violation(lambda: (lock / marker).unlink(missing_ok=True))
                _retry_sharing_violation(lambda: _remove_empty_lock(lock))
            except OSError as err:
                _warn_io("release saved-failure lock at", lock, err)
        else:
            shutil.rmtree(staged, ignore_errors=True)


def _with_failure_lock(path: Path, work: Callable[[], T]) -> T:
    tlock = _thread_lock_for(path)
    with tlock:
        return _with_dir_lock(path, work)


def _base_key(entry: FailureDbEntry) -> tuple[Any, ...]:
    return (
        entry.v,
        entry.test_id,
        entry.origin.property,
        entry.origin.operator,
        entry.origin.verdict,
        entry.token,
        entry.flaky,
        entry.recorded_at,
    )


def _row_key(row: _SavedRow) -> tuple[Any, ...]:
    return (
        _base_key(row.entry),
        row.has_test_file,
        row.entry.test_file,
        row.entry.describe_path,
    )


def _legacy_token_file(token: str) -> str | None:
    try:
        dec = token_decode(token)
        return dec.identity.file if dec.identity is not None else None
    except (TokenDecodeError, CoreError, ValueError):
        return None


def _simpler_token(new_token: str, old_token: str) -> bool:
    if new_token == old_token:
        return False
    try:
        newer = token_decode(new_token).tape.atoms
    except (TokenDecodeError, CoreError, ValueError):
        return False
    try:
        older = token_decode(old_token).tape.atoms
    except (TokenDecodeError, CoreError, ValueError):
        return True
    if len(newer) != len(older):
        return len(newer) < len(older)
    for a, b in zip(newer, older, strict=True):
        x = rank_of(a.value, a.width, a.shrink_toward)
        y = rank_of(b.value, b.width, b.shrink_toward)
        if x != y:
            return x < y
    return False


class FailureFile:
    def __init__(
        self, test_id: str, directory: str | os.PathLike[str] | None
    ) -> None:
        self.path: Path | None = (
            None if directory is None else Path(directory) / sanitize_test_id(test_id)
        )

    def load_rows(self) -> list[_SavedRow] | None:
        if self.path is None:
            return None
        try:
            return _read_rows(self.path)
        except OSError as err:
            _warn_io("read saved failures from", self.path, err)
            return []

    def load(self) -> list[FailureDbEntry] | None:
        rows = self.load_rows()
        if rows is None:
            return None
        return [row.entry for row in rows]

    def update_rows(
        self, change: Callable[[list[_SavedRow]], Sequence[_SavedRow]]
    ) -> str | None:
        if self.path is None:
            return None
        try:
            return _with_failure_lock(
                self.path, lambda: self._save_rows(change(_read_rows(self.path)))
            )
        except (OSError, TimeoutError) as err:
            _warn_io("save failures to", self.path, err)
            return None

    def update(
        self, change: Callable[[list[FailureDbEntry]], Sequence[FailureDbEntry]]
    ) -> str | None:
        if self.path is None:
            return None
        try:
            return _with_failure_lock(
                self.path,
                lambda: self.save(change([row.entry for row in _read_rows(self.path)])),
            )
        except (OSError, TimeoutError) as err:
            _warn_io("save failures to", self.path, err)
            return None

    def _save_rows(self, rows: Sequence[_SavedRow]) -> str | None:
        if self.path is None:
            return None
        if not rows:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError as err:
                _warn_io("remove saved failures at", self.path, err)
                return None
            return str(self.path)

        sorted_rows = sorted(rows, key=_row_sort_key)
        lines = [_serialize_row(row) for row in sorted_rows]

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

    def save(self, entries: Sequence[FailureDbEntry]) -> str | None:
        rows = [
            _SavedRow(entry=e, has_test_file=e.test_file is not None, raw_line=None)
            for e in entries
        ]
        return self._save_rows(rows)


class ScopedFailureFile:
    """The slice of a shared failure file owned by one `(test_id, test_file)` property.

    Foreign entries (other `test_id`s, other `test_file`s, or entries with a foreign
    `describePath`) are hidden from this run's core and preserved byte-for-byte on write.
    Writes compute a delta relative to the snapshot handed to the core and apply it under
    an interprocess lock so concurrent workers cannot overwrite each other's failures.
    """

    def __init__(
        self,
        file: FailureFile,
        test_id: str,
        test_file: str | None,
    ) -> None:
        self._file = file
        self._test_id = test_id
        self._test_file = test_file
        self._visible: list[_SavedRow] = []

    @property
    def path(self) -> Path | None:
        return self._file.path

    def _owns(self, row: _SavedRow) -> bool:
        entry = row.entry
        if entry.test_id != self._test_id:
            return False
        if entry.describe_path is not None:
            return False
        if row.has_test_file:
            return entry.test_file == self._test_file
        # Legacy entry without `testFile`: check decoded token's file identity when present.
        tok_file = _legacy_token_file(entry.token)
        return tok_file is None or tok_file == self._test_file

    def load(self) -> list[FailureDbEntry] | None:
        all_rows = self._file.load_rows()
        if all_rows is None:
            return None
        self._visible = [row for row in all_rows if self._owns(row)]
        return [row.entry for row in self._visible]

    def save(
        self,
        entries: Sequence[FailureDbEntry],
        *,
        retained_tokens: Collection[tuple[str, str]] = (),
    ) -> str | None:
        if self._file.path is None:
            return None
        retained_set = frozenset(retained_tokens)
        visible_keys = {_row_key(r) for r in self._visible}
        remaining = list(self._visible)
        updates: list[_SavedRow] = []
        for e in entries:
            key = _base_key(e)
            idx = next(
                (i for i, old in enumerate(remaining) if _base_key(old.entry) == key),
                -1,
            )
            if idx >= 0:
                remaining.pop(idx)
                continue
            scoped_entry = FailureDbEntry(
                test_id=e.test_id,
                origin=e.origin,
                token=e.token,
                flaky=e.flaky,
                recorded_at=e.recorded_at,
                v=e.v,
                test_file=self._test_file,
                describe_path=None,
            )
            updates.append(_SavedRow(entry=scoped_entry, has_test_file=True, raw_line=None))

        if not updates and not remaining:
            return str(self._file.path)

        def _apply(latest: list[_SavedRow]) -> list[_SavedRow]:
            observed = list(remaining)
            kept: list[_SavedRow] = []
            for row in latest:
                if not self._owns(row):
                    kept.append(row)
                    continue
                idx = next(
                    (i for i, old in enumerate(observed) if _row_key(old) == _row_key(row)),
                    -1,
                )
                if idx >= 0:
                    observed.pop(idx)
                    continue
                kept.append(row)

            for u in updates:
                if any(
                    self._owns(old)
                    and old.entry.test_id == u.entry.test_id
                    and old.entry.token == u.entry.token
                    for old in kept
                ):
                    continue
                idx = next(
                    (
                        i
                        for i, old in enumerate(kept)
                        if (old.has_test_file or _row_key(old) in visible_keys)
                        and self._owns(old)
                        and old.entry.origin == u.entry.origin
                        and (old.entry.test_id, old.entry.token) not in retained_set
                    ),
                    -1,
                )
                if idx < 0:
                    kept.append(u)
                elif (
                    _row_key(kept[idx]) in visible_keys
                    or u.entry.flaky
                    or _simpler_token(u.entry.token, kept[idx].entry.token)
                ):
                    kept[idx] = u
            return kept

        return self._file.update_rows(_apply)
