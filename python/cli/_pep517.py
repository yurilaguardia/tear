"""In-tree PEP 517 backend for tear-cli.

`tear-cli` is a platform wheel carrying the native `tear` binary and must be
assembled by the platform build scripts rather than built directly from source
by pip/setuptools.
"""

from __future__ import annotations

from typing import Any

_ERROR_MESSAGE = (
    "`tear-cli` is a platform wheel carrying the native `tear` binary and cannot be built "
    "directly from source via `pip install ./python/cli`. Build platform wheels with "
    "`python3 python/scripts/build_macos_arm64.py` (macOS arm64) or "
    "`python3 python/scripts/build_linux_x86_64.py` (Linux x86_64), then install from the "
    "built wheel directory with `pip install --no-index --find-links <dist> tear-cli`."
)


def get_requires_for_build_wheel(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def get_requires_for_build_editable(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def get_requires_for_build_sdist(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    raise RuntimeError(_ERROR_MESSAGE)


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    raise RuntimeError(_ERROR_MESSAGE)


def build_sdist(
    sdist_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    raise RuntimeError(_ERROR_MESSAGE)
