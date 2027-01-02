"""PEP 517 build backend guard for tear-pbt.

`tear-pbt` bundles a platform-specific native shared library (`libtear_pbt_ffi`).
Building a wheel directly from source with setuptools would emit an untagged
universal wheel missing the target platform's native library. Platform wheels
must be built using the dedicated release wheel builders.
"""

from __future__ import annotations

from typing import Any

_WHEEL_ERROR = (
    "tear-pbt cannot build a wheel directly from source because it bundles a "
    "platform-specific native library (libtear_pbt_ffi).\n"
    "Build platform wheels with:\n"
    "  - macOS arm64:  python3 python/scripts/build_macos_arm64.py\n"
    "  - Linux x86_64: python3 python/scripts/build_linux_x86_64.py\n"
    "For local development in a source checkout, build the native library with "
    "`python3 pbt/python/scripts/build_core.py` and use an editable install (`pip install -e ./pbt/python`)."
)


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    raise RuntimeError(_WHEEL_ERROR)


def build_sdist(
    sdist_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    from setuptools import build_meta as _orig

    return _orig.build_sdist(sdist_directory, config_settings=config_settings)


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    from setuptools import build_meta as _orig

    return _orig.build_editable(
        wheel_directory,
        config_settings=config_settings,
        metadata_directory=metadata_directory,
    )


def get_requires_for_build_wheel(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    return []


def get_requires_for_build_sdist(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    from setuptools import build_meta as _orig

    return list(_orig.get_requires_for_build_sdist(config_settings=config_settings))


def get_requires_for_build_editable(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    from setuptools import build_meta as _orig

    return list(_orig.get_requires_for_build_editable(config_settings=config_settings))


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    raise RuntimeError(_WHEEL_ERROR)


def prepare_metadata_for_build_editable(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    from setuptools import build_meta as _orig

    return _orig.prepare_metadata_for_build_editable(
        metadata_directory, config_settings=config_settings
    )
