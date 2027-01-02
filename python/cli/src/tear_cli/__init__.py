"""Locate and invoke the packaged native `tear` CLI binary."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

__all__ = ["binary_path", "main"]


def _exe_name() -> str:
    return "tear.exe" if sys.platform == "win32" else "tear"


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if os.name == "posix":
        return os.access(path, os.X_OK)
    return True


def _candidate_script_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[str] = set()

    def add(raw: str | Path | None) -> None:
        if not raw:
            return
        p = Path(raw)
        key = str(p)
        if key not in seen:
            seen.add(key)
            dirs.append(p)

    # 1. Active environment scripts directory (where PEP 427 .data/scripts installs `tear`).
    add(sysconfig.get_path("scripts"))

    # 2. Directory containing the active Python executable (unresolved first for venv symlinks).
    if sys.executable:
        exe = Path(sys.executable)
        add(exe.parent)
        try:
            add(exe.resolve().parent)
        except OSError:
            pass

    # 3. Prefix bin/Scripts fallback (covers embedded / relocatable venv layouts).
    if sys.prefix:
        prefix = Path(sys.prefix)
        add(prefix / ("Scripts" if sys.platform == "win32" else "bin"))

    # 4. User-scheme scripts directory (covers `pip install --user`).
    user_scheme = "nt_user" if os.name == "nt" else "posix_user"
    try:
        add(sysconfig.get_path("scripts", user_scheme))
    except KeyError:
        pass

    return dirs


def binary_path() -> Path:
    """Return the path to the native `tear` CLI executable.

    Resolution order:
    1. ``TEAR_BIN`` environment variable (if set).
    2. Active Python environment scripts directory (``sysconfig.get_path("scripts")``).
    3. ``Path(sys.executable).parent`` and prefix/user script directories.
    4. ``PATH`` lookup via ``shutil.which``.
    """
    override = os.environ.get("TEAR_BIN")
    if override:
        override_path = Path(override)
        if not _is_executable_file(override_path):
            raise FileNotFoundError(
                f"TEAR_BIN points to a missing or non-executable file: {override_path}"
            )
        return override_path

    exe = _exe_name()
    searched: list[Path] = []
    for directory in _candidate_script_dirs():
        candidate = directory / exe
        searched.append(candidate)
        if _is_executable_file(candidate):
            return candidate

    found = shutil.which(exe)
    if found:
        return Path(found)

    searched_str = ", ".join(str(p) for p in searched)
    raise FileNotFoundError(
        f"could not find the `{exe}` CLI executable (searched {searched_str} and PATH). "
        "Install `tear-cli` (or `tear`), or set TEAR_BIN."
    )


def main(argv: Sequence[str] | None = None, *, exec_process: bool = False) -> int:
    """Run the native `tear` CLI with the given arguments.

    When ``exec_process`` is True on POSIX, replaces the current process via
    ``os.execv`` so signals, exit codes, and TTY handling behave identically to
    invoking ``tear`` directly. Otherwise runs a subprocess and returns its exit code.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    binary = binary_path()
    cmd = [str(binary), *args]
    if exec_process and os.name == "posix":
        os.execv(cmd[0], cmd)
    completed = subprocess.run(cmd, check=False)
    return completed.returncode
