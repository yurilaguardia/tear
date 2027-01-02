"""Locate and invoke the packaged native `tear` CLI binary."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import site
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


def _user_scheme_names() -> tuple[str, ...]:
    schemes: list[str] = []
    get_preferred = getattr(sysconfig, "get_preferred_scheme", None)
    if callable(get_preferred):
        try:
            preferred = get_preferred("user")
            if preferred:
                schemes.append(preferred)
        except KeyError:
            pass
    fallback = "nt_user" if os.name == "nt" else "posix_user"
    if fallback not in schemes:
        schemes.append(fallback)
    return tuple(schemes)


def _user_site_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[str] = set()

    def add(raw: str | Path | None) -> None:
        if not raw:
            return
        try:
            resolved = Path(raw).resolve()
        except OSError:
            return
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            dirs.append(resolved)

    try:
        add(site.getusersitepackages())
    except Exception:
        pass

    for scheme in _user_scheme_names():
        for path_name in ("purelib", "platlib"):
            try:
                add(sysconfig.get_path(path_name, scheme))
            except KeyError:
                pass

    return dirs


def _user_script_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[str] = set()
    for scheme in _user_scheme_names():
        try:
            raw = sysconfig.get_path("scripts", scheme)
        except KeyError:
            continue
        if not raw:
            continue
        p = Path(raw)
        key = str(p)
        if key not in seen:
            seen.add(key)
            dirs.append(p)
    return dirs


def _is_user_install() -> bool:
    try:
        module_path = Path(__file__).resolve()
    except OSError:
        return False
    return any(module_path.is_relative_to(user_dir) for user_dir in _user_site_dirs())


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

    user_install = _is_user_install()
    if user_install:
        # When tear_cli itself is installed in user site-packages (`pip install --user`),
        # prefer the matching user scripts directory over system-wide scripts.
        for user_scripts in _user_script_dirs():
            add(user_scripts)

    # Active environment scripts directory (where PEP 427 .data/scripts installs `tear`).
    add(sysconfig.get_path("scripts"))

    # Directory containing the active Python executable (unresolved first for venv symlinks).
    if sys.executable:
        exe = Path(sys.executable)
        add(exe.parent)
        try:
            add(exe.resolve().parent)
        except OSError:
            pass

    # Prefix bin/Scripts fallback (covers embedded / relocatable venv layouts).
    if sys.prefix:
        prefix = Path(sys.prefix)
        add(prefix / ("Scripts" if sys.platform == "win32" else "bin"))

    # User-scheme scripts directory fallback when not already checked first.
    if not user_install:
        for user_scripts in _user_script_dirs():
            add(user_scripts)

    return dirs


def _resolve_existing_path(raw: str | Path) -> Path | None:
    """Resolve an existing path following symlinks before collapsing `..`."""
    try:
        return Path(raw).resolve(strict=True)
    except OSError:
        return None


def _resolve_override(raw: str) -> Path:
    has_sep = os.sep in raw or (os.altsep is not None and os.altsep in raw)
    if has_sep:
        candidate = _resolve_existing_path(raw)
        if candidate is None or not _is_executable_file(candidate):
            display = candidate if candidate is not None else raw
            raise FileNotFoundError(
                f"TEAR_BIN points to a missing or non-executable file: {display}"
            )
        return candidate

    local_candidate = _resolve_existing_path(raw)
    if local_candidate is not None and _is_executable_file(local_candidate):
        return local_candidate

    found = shutil.which(raw)
    if found:
        resolved_found = _resolve_existing_path(found)
        if resolved_found is not None and _is_executable_file(resolved_found):
            return resolved_found

    raise FileNotFoundError(f"TEAR_BIN points to a missing or non-executable file: {raw}")


def binary_path() -> Path:
    """Return the absolute path to the native `tear` CLI executable.

    Resolution order:
    1. ``TEAR_BIN`` environment variable (if set; relative paths are resolved against
       the current working directory and bare names fall back to ``PATH``).
    2. When ``tear_cli`` itself is installed under the user site-packages directory
       (e.g. ``pip install --user``), the user-scheme scripts directory first.
    3. Active Python environment scripts directory (``sysconfig.get_path("scripts")``),
       ``Path(sys.executable).parent``, prefix scripts, and user-scheme fallback.
    4. ``PATH`` lookup via ``shutil.which``.
    """
    override = os.environ.get("TEAR_BIN")
    if override:
        return _resolve_override(override)

    exe = _exe_name()
    searched: list[Path] = []
    for directory in _candidate_script_dirs():
        raw_candidate = directory / exe
        if ".." in raw_candidate.parts:
            resolved_candidate = _resolve_existing_path(raw_candidate)
            searched.append(
                resolved_candidate
                if resolved_candidate is not None
                else Path(os.path.abspath(raw_candidate))
            )
            if resolved_candidate is not None and _is_executable_file(resolved_candidate):
                return resolved_candidate
        else:
            candidate = Path(os.path.abspath(raw_candidate))
            searched.append(candidate)
            if _is_executable_file(candidate):
                return candidate

    found = shutil.which(exe)
    if found:
        resolved_found = _resolve_existing_path(found)
        if resolved_found is not None and _is_executable_file(resolved_found):
            return resolved_found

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
