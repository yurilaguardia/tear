#!/usr/bin/env python3
"""Stdlib-only PEP 427 wheel builder and version-consistency checker for tear.

Uses only the Python >= 3.11 standard library so wheels can be built cleanly on
fresh macOS or Ubuntu machines without third-party Python build tools.

Usage:
    python3 python/scripts/_wheel_builder.py --check
"""

from __future__ import annotations

import argparse
import base64
import csv
import ctypes
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tomllib
from typing import Any, Sequence
import zipfile

GENERATOR_NAME = "tear-wheel-builder"
REPRODUCIBLE_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
MODE_FILE = 0o100644 << 16
MODE_EXEC = 0o100755 << 16

EXCLUDED_DIR_NAMES = frozenset(
    {"__pycache__", "tests", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)
EXCLUDED_DIR_SUFFIXES = (".egg-info", ".dist-info")
EXCLUDED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db"})
EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})
NATIVE_LIB_SUFFIXES = frozenset({".dylib", ".so", ".dll", ".pyd"})
EXPECTED_PBT_ABI_VERSION = 2

_PEP440_RE = re.compile(
    r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?$"
)
_TEAR_VERSION_RE = re.compile(r"^tear\s+(\S+)$")

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class WheelEntry:
    """A single file entry to pack into a wheel."""

    arcname: str
    data: bytes
    executable: bool = False


@dataclass(frozen=True)
class WheelMetadata:
    """Core Metadata 2.1 fields for a wheel's METADATA file."""

    name: str
    version: str
    summary: str
    license_name: str
    requires_python: str
    requires_dist: tuple[str, ...] = ()
    description: str = ""
    description_content_type: str | None = None


def normalize_dist_name(name: str) -> str:
    """Normalize a distribution name per PEP 427 for filenames and .dist-info."""
    return re.sub(r"[-_.]+", "_", name.strip()).lower()


def assert_valid_version(version: str) -> None:
    if not _PEP440_RE.match(version):
        raise ValueError(f"invalid PEP 440 version string: {version!r}")


def format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MiB"
    return f"{num_bytes / 1024:.1f} KiB"


def read_cargo_version(repo_root: Path = DEFAULT_REPO_ROOT) -> str:
    """Read the canonical tear version from crates/tear-cli/Cargo.toml."""
    cli_cargo = repo_root / "crates" / "tear-cli" / "Cargo.toml"
    if not cli_cargo.is_file():
        raise FileNotFoundError(f"missing {cli_cargo}")

    cli_data = tomllib.loads(cli_cargo.read_text(encoding="utf-8"))
    pkg = cli_data.get("package", {})
    version = pkg.get("version")
    if isinstance(version, str) and version:
        return version

    if isinstance(version, dict) and version.get("workspace") is True:
        root_cargo = repo_root / "Cargo.toml"
        if root_cargo.is_file():
            root_data = tomllib.loads(root_cargo.read_text(encoding="utf-8"))
            ws_ver = root_data.get("workspace", {}).get("package", {}).get("version")
            if isinstance(ws_ver, str) and ws_ver:
                return ws_ver

    raise ValueError(f"could not determine package.version from {cli_cargo}")


def read_pyproject(pyproject_path: Path) -> dict[str, Any]:
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"missing {pyproject_path}")
    return tomllib.loads(pyproject_path.read_text(encoding="utf-8"))


def _extract_license(raw_license: Any) -> str:
    if isinstance(raw_license, str):
        return raw_license
    if isinstance(raw_license, dict):
        text = raw_license.get("text")
        if isinstance(text, str):
            return text
    return ""


def _extract_readme(project: dict[str, Any], pkg_dir: Path) -> tuple[str, str | None]:
    raw_readme = project.get("readme")
    readme_path: Path | None = None
    content_type: str | None = None

    if isinstance(raw_readme, str):
        readme_path = pkg_dir / raw_readme
        if not readme_path.is_file():
            raise FileNotFoundError(f"configured readme not found: {readme_path}")
    elif isinstance(raw_readme, dict):
        if "file" in raw_readme:
            readme_path = pkg_dir / str(raw_readme["file"])
            if not readme_path.is_file():
                raise FileNotFoundError(f"configured readme not found: {readme_path}")
            content_type = raw_readme.get("content-type")
        elif "text" in raw_readme:
            return str(raw_readme["text"]), raw_readme.get("content-type")
    else:
        sibling = pkg_dir / "README.md"
        if sibling.is_file():
            readme_path = sibling

    if readme_path is None:
        return "", None

    text = readme_path.read_text(encoding="utf-8")
    if content_type is None:
        suffix = readme_path.suffix.lower()
        if suffix in (".md", ".markdown"):
            content_type = "text/markdown"
        elif suffix == ".rst":
            content_type = "text/x-rst"
        else:
            content_type = "text/plain"
    return text, content_type


def metadata_from_pyproject(pyproject_path: Path) -> WheelMetadata:
    data = read_pyproject(pyproject_path)
    project = data.get("project")
    if not isinstance(project, dict):
        raise ValueError(f"{pyproject_path} is missing [project] table")

    name = str(project["name"])
    version = str(project["version"])
    assert_valid_version(version)
    summary = str(project.get("description", "")).replace("\n", " ").strip()
    license_name = _extract_license(project.get("license"))
    requires_python = str(project.get("requires-python", ""))
    raw_deps = project.get("dependencies", [])
    requires_dist = tuple(str(dep) for dep in raw_deps)
    description, content_type = _extract_readme(project, pyproject_path.parent)

    return WheelMetadata(
        name=name,
        version=version,
        summary=summary,
        license_name=license_name,
        requires_python=requires_python,
        requires_dist=requires_dist,
        description=description,
        description_content_type=content_type,
    )


def render_metadata(meta: WheelMetadata) -> bytes:
    """Render Core Metadata 2.1 bytes for .dist-info/METADATA."""
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta.name}",
        f"Version: {meta.version}",
    ]
    if meta.summary:
        lines.append(f"Summary: {meta.summary}")
    if meta.license_name:
        lines.append(f"License: {meta.license_name}")
    if meta.requires_python:
        lines.append(f"Requires-Python: {meta.requires_python}")
    for dep in meta.requires_dist:
        lines.append(f"Requires-Dist: {dep}")
    if meta.description:
        if meta.description_content_type:
            lines.append(f"Description-Content-Type: {meta.description_content_type}")
        body = meta.description.replace("\r\n", "\n")
        if not body.endswith("\n"):
            body += "\n"
        return ("\n".join(lines) + "\n\n" + body).encode("utf-8")
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_wheel_file(tag: str, root_is_purelib: bool) -> bytes:
    """Render .dist-info/WHEEL bytes per PEP 427."""
    lines = [
        "Wheel-Version: 1.0",
        f"Generator: {GENERATOR_NAME}",
        f"Root-Is-Purelib: {'true' if root_is_purelib else 'false'}",
        f"Tag: {tag}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def record_hash(data: bytes) -> str:
    """Compute PEP 427 sha256=<urlsafe-base64-no-padding> digest."""
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def render_record(entries: Sequence[tuple[str, bytes]], record_arcname: str) -> bytes:
    """Render .dist-info/RECORD CSV bytes per PEP 427."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for arcname, data in entries:
        writer.writerow([arcname, record_hash(data), str(len(data))])
    writer.writerow([record_arcname, "", ""])
    return buf.getvalue().encode("utf-8")


def _validate_arcname(arcname: str) -> str:
    normalized = arcname.replace("\\", "/")
    if not normalized or normalized.startswith("/") or normalized.endswith("/"):
        raise ValueError(f"invalid wheel archive path: {arcname!r}")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe wheel archive path: {arcname!r}")
    return normalized


def _is_excluded_dir(name: str) -> bool:
    return (
        name in EXCLUDED_DIR_NAMES
        or name.startswith(".")
        or name.endswith(EXCLUDED_DIR_SUFFIXES)
    )


def collect_package_entries(
    src_dir: Path,
    *,
    exclude_native_libs: bool = False,
) -> list[WheelEntry]:
    """Collect package files under src_dir, filtering caches, metadata, tests, and native libs."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"package source directory not found: {src_dir}")

    collected: list[WheelEntry] = []
    for root, dirs, files in os.walk(src_dir):
        # Prune excluded, hidden, and stray metadata directories deterministically.
        dirs[:] = sorted(d for d in dirs if not _is_excluded_dir(d))
        root_path = Path(root)
        for filename in sorted(files):
            if filename in EXCLUDED_FILE_NAMES:
                continue
            path = root_path / filename
            suffix = path.suffix.lower()
            if suffix in EXCLUDED_SUFFIXES:
                continue
            if exclude_native_libs and suffix in NATIVE_LIB_SUFFIXES:
                continue
            rel = path.relative_to(src_dir).as_posix()
            mode = path.stat().st_mode
            is_exec = bool(mode & stat.S_IXUSR) or suffix in (".dylib", ".so")
            collected.append(
                WheelEntry(
                    arcname=rel,
                    data=path.read_bytes(),
                    executable=is_exec,
                )
            )

    collected.sort(key=lambda e: e.arcname)
    return collected


def build_wheel(
    *,
    out_dir: Path,
    metadata: WheelMetadata,
    tag: str,
    root_is_purelib: bool,
    entries: Sequence[WheelEntry],
    license_path: Path | None = None,
) -> Path:
    """Write a deterministic, PEP 427-compliant .whl archive and return its path."""
    assert_valid_version(metadata.version)
    dist = normalize_dist_name(metadata.name)
    dist_info = f"{dist}-{metadata.version}.dist-info"
    record_arcname = f"{dist_info}/RECORD"

    all_entries: list[WheelEntry] = []
    seen: set[str] = set()

    def add_entry(entry: WheelEntry) -> None:
        arc = _validate_arcname(entry.arcname)
        if arc == record_arcname:
            raise ValueError("RECORD must not be passed in entries")
        if arc in seen:
            raise ValueError(f"duplicate wheel entry: {arc}")
        seen.add(arc)
        all_entries.append(WheelEntry(arcname=arc, data=entry.data, executable=entry.executable))

    for entry in entries:
        add_entry(entry)

    add_entry(WheelEntry(f"{dist_info}/METADATA", render_metadata(metadata), executable=False))
    add_entry(
        WheelEntry(
            f"{dist_info}/WHEEL",
            render_wheel_file(tag=tag, root_is_purelib=root_is_purelib),
            executable=False,
        )
    )
    if license_path is not None:
        if not license_path.is_file():
            raise FileNotFoundError(f"missing LICENSE file: {license_path}")
        add_entry(
            WheelEntry(
                f"{dist_info}/licenses/LICENSE",
                license_path.read_bytes(),
                executable=False,
            )
        )

    all_entries.sort(key=lambda e: e.arcname)
    record_bytes = render_record([(e.arcname, e.data) for e in all_entries], record_arcname)

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / f"{dist}-{metadata.version}-{tag}.whl"
    tmp_path = wheel_path.with_suffix(".whl.tmp")

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for entry in all_entries:
                info = zipfile.ZipInfo(filename=entry.arcname, date_time=REPRODUCIBLE_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3  # Unix
                info.external_attr = MODE_EXEC if entry.executable else MODE_FILE
                zf.writestr(info, entry.data)

            rec_info = zipfile.ZipInfo(filename=record_arcname, date_time=REPRODUCIBLE_ZIP_DATE)
            rec_info.compress_type = zipfile.ZIP_DEFLATED
            rec_info.create_system = 3
            rec_info.external_attr = MODE_FILE
            zf.writestr(rec_info, record_bytes)
        tmp_path.replace(wheel_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return wheel_path


def build_meta_wheel(repo_root: Path, out_dir: Path) -> Path:
    """Build the pure-Python `tear` meta-package wheel (`py3-none-any`)."""
    meta = metadata_from_pyproject(repo_root / "python" / "pyproject.toml")
    return build_wheel(
        out_dir=out_dir,
        metadata=meta,
        tag="py3-none-any",
        root_is_purelib=True,
        entries=[],
        license_path=repo_root / "LICENSE",
    )


def build_host_wheel(repo_root: Path, out_dir: Path) -> Path:
    """Build the pure-Python `tear-host` wheel (`py3-none-any`)."""
    host_dir = repo_root / "hosts" / "python"
    meta = metadata_from_pyproject(host_dir / "pyproject.toml")
    entries = collect_package_entries(host_dir / "src", exclude_native_libs=True)
    return build_wheel(
        out_dir=out_dir,
        metadata=meta,
        tag="py3-none-any",
        root_is_purelib=True,
        entries=entries,
        license_path=repo_root / "LICENSE",
    )


def build_pbt_wheel(
    repo_root: Path,
    out_dir: Path,
    *,
    platform_tag: str,
    native_lib_path: Path,
    native_lib_name: str | None = None,
) -> Path:
    """Build the platform `tear-pbt` wheel with ONLY the target native library."""
    if not native_lib_path.is_file() or native_lib_path.stat().st_size == 0:
        raise FileNotFoundError(f"native tear-pbt library missing or empty: {native_lib_path}")

    pbt_dir = repo_root / "pbt" / "python"
    meta = metadata_from_pyproject(pbt_dir / "pyproject.toml")
    entries = collect_package_entries(pbt_dir / "src", exclude_native_libs=True)
    lib_name = native_lib_name or native_lib_path.name
    entries.append(
        WheelEntry(
            arcname=f"tear_pbt/_core/{lib_name}",
            data=native_lib_path.read_bytes(),
            executable=True,
        )
    )
    return build_wheel(
        out_dir=out_dir,
        metadata=meta,
        tag=f"py3-none-{platform_tag}",
        root_is_purelib=False,
        entries=entries,
        license_path=repo_root / "LICENSE",
    )


def build_cli_wheel(
    repo_root: Path,
    out_dir: Path,
    *,
    platform_tag: str,
    tear_bin_path: Path,
    binary_name: str = "tear",
) -> Path:
    """Build the platform `tear-cli` wheel packing the native binary in .data/scripts/."""
    if not tear_bin_path.is_file() or tear_bin_path.stat().st_size == 0:
        raise FileNotFoundError(f"tear CLI binary missing or empty: {tear_bin_path}")

    cli_dir = repo_root / "python" / "cli"
    meta = metadata_from_pyproject(cli_dir / "pyproject.toml")
    dist = normalize_dist_name(meta.name)
    entries = collect_package_entries(cli_dir / "src", exclude_native_libs=True)
    entries.append(
        WheelEntry(
            arcname=f"{dist}-{meta.version}.data/scripts/{binary_name}",
            data=tear_bin_path.read_bytes(),
            executable=True,
        )
    )
    return build_wheel(
        out_dir=out_dir,
        metadata=meta,
        tag=f"py3-none-{platform_tag}",
        root_is_purelib=False,
        entries=entries,
        license_path=repo_root / "LICENSE",
    )


def verify_tear_binary_version(binary_path: Path, expected_version: str) -> None:
    """Execute `<binary> --version` and assert it matches `tear <expected_version>`."""
    if not binary_path.is_file():
        raise FileNotFoundError(f"tear binary not found: {binary_path}")

    proc = subprocess.run(
        [str(binary_path), "--version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"{binary_path} --version exited with {proc.returncode}"
            + (f": {detail}" if detail else "")
        )

    output = proc.stdout or proc.stderr or ""
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    match = _TEAR_VERSION_RE.match(first_line)
    if match is None:
        raise RuntimeError(
            f"unexpected `{binary_path} --version` output: {first_line!r}"
        )
    actual_version = match.group(1)
    if actual_version != expected_version:
        raise RuntimeError(
            f"binary `{binary_path}` reports version {actual_version!r}, expected {expected_version!r}"
        )


def verify_pbt_lib_abi(
    lib_path: Path,
    *,
    expected_abi: int = EXPECTED_PBT_ABI_VERSION,
) -> int:
    """Load lib_path via ctypes and assert tear_pbt_abi_version() == expected_abi."""
    resolved = lib_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"native tear-pbt library not found: {resolved}")

    try:
        lib = ctypes.CDLL(str(resolved))
    except OSError as exc:
        raise RuntimeError(f"failed to load native tear-pbt library {resolved}: {exc}") from exc

    try:
        abi_fn = lib.tear_pbt_abi_version
    except AttributeError as exc:
        raise RuntimeError(
            f"native tear-pbt library {resolved} is missing required symbol 'tear_pbt_abi_version'"
        ) from exc

    abi_fn.argtypes = []
    abi_fn.restype = ctypes.c_uint32
    actual_abi = int(abi_fn())
    if actual_abi != expected_abi:
        raise RuntimeError(
            f"native tear-pbt library {resolved} reports ABI {actual_abi}, expected {expected_abi}"
        )
    return actual_abi


def verify_wheel(wheel_path: Path) -> list[str]:
    """Verify PEP 427 invariants of a built wheel. Returns a list of error strings."""
    errors: list[str] = []
    if not wheel_path.is_file():
        return [f"wheel file not found: {wheel_path}"]

    if wheel_path.suffix != ".whl":
        errors.append(f"wheel filename does not end with .whl: {wheel_path.name}")

    with zipfile.ZipFile(wheel_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            return [f"corrupt zip member in {wheel_path.name}: {bad_member}"]

        infos = zf.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            errors.append(f"duplicate entries in {wheel_path.name}")

        dist_info_dirs = sorted(
            {
                name.split("/", 1)[0]
                for name in names
                if "/" in name and name.split("/", 1)[0].endswith(".dist-info")
            }
        )
        if len(dist_info_dirs) != 1:
            errors.append(
                f"expected exactly one .dist-info directory in {wheel_path.name}, found {dist_info_dirs}"
            )
            return errors

        dist_info = dist_info_dirs[0]
        wheel_file_name = f"{dist_info}/WHEEL"
        metadata_file_name = f"{dist_info}/METADATA"
        record_file_name = f"{dist_info}/RECORD"

        for required in (wheel_file_name, metadata_file_name, record_file_name):
            if required not in names:
                errors.append(f"missing required {required} in {wheel_path.name}")
        if errors:
            return errors

        # Check WHEEL headers and filename tag match.
        wheel_headers: dict[str, list[str]] = {}
        for raw_line in zf.read(wheel_file_name).decode("utf-8").splitlines():
            if not raw_line.strip():
                continue
            if ":" not in raw_line:
                errors.append(f"malformed WHEEL line: {raw_line!r}")
                continue
            key, value = raw_line.split(":", 1)
            wheel_headers.setdefault(key.strip(), []).append(value.strip())

        if wheel_headers.get("Wheel-Version") != ["1.0"]:
            errors.append(f"unexpected Wheel-Version: {wheel_headers.get('Wheel-Version')}")
        if wheel_headers.get("Root-Is-Purelib") not in (["true"], ["false"]):
            errors.append(f"invalid Root-Is-Purelib: {wheel_headers.get('Root-Is-Purelib')}")
        tags = wheel_headers.get("Tag", [])
        if not tags:
            errors.append("WHEEL file is missing Tag header")
        else:
            dist_ver = dist_info.removesuffix(".dist-info")
            expected_stem = f"{dist_ver}-{tags[0]}"
            if wheel_path.stem != expected_stem:
                errors.append(
                    f"wheel filename stem {wheel_path.stem!r} does not match WHEEL metadata {expected_stem!r}"
                )

        # Check METADATA required fields.
        meta_raw = zf.read(metadata_file_name).decode("utf-8")
        header_block = meta_raw.split("\n\n", 1)[0]
        meta_headers: dict[str, list[str]] = {}
        for raw_line in header_block.splitlines():
            if ":" in raw_line:
                key, value = raw_line.split(":", 1)
                meta_headers.setdefault(key.strip(), []).append(value.strip())

        for required_key in ("Metadata-Version", "Name", "Version"):
            if not meta_headers.get(required_key):
                errors.append(f"METADATA missing required header {required_key}")

        # Check forbidden files and executable permissions.
        for info in infos:
            parts = info.filename.split("/")
            if any(p in EXCLUDED_DIR_NAMES for p in parts):
                errors.append(f"forbidden directory in wheel: {info.filename}")
            if any(p.endswith(".egg-info") for p in parts):
                errors.append(f"forbidden .egg-info directory in wheel: {info.filename}")
            for idx, part in enumerate(parts):
                if part.endswith(".dist-info") and not (idx == 0 and part == dist_info):
                    errors.append(
                        f"forbidden foreign or nested .dist-info directory in wheel: {info.filename}"
                    )
                    break
            basename = parts[-1]
            if basename in EXCLUDED_FILE_NAMES or Path(basename).suffix.lower() in EXCLUDED_SUFFIXES:
                errors.append(f"forbidden file in wheel: {info.filename}")

            unix_mode = (info.external_attr >> 16) & 0o777
            is_script = len(parts) >= 3 and parts[0].endswith(".data") and parts[1] == "scripts"
            is_native_lib = Path(basename).suffix.lower() in (".dylib", ".so")
            if (is_script or is_native_lib) and (unix_mode & 0o111) != 0o111:
                errors.append(
                    f"expected executable permissions (0o755) on {info.filename}, got {oct(unix_mode)}"
                )

        # Verify RECORD digests and sizes.
        record_text = zf.read(record_file_name).decode("utf-8")
        record_rows = list(csv.reader(io.StringIO(record_text)))
        recorded_paths: set[str] = set()

        for row in record_rows:
            if len(row) != 3:
                errors.append(f"malformed RECORD row: {row!r}")
                continue
            rec_path, rec_hash, rec_size = row
            if rec_path in recorded_paths:
                errors.append(f"duplicate RECORD entry: {rec_path}")
                continue
            recorded_paths.add(rec_path)

            if rec_path == record_file_name:
                if rec_hash != "" or rec_size != "":
                    errors.append(f"RECORD self-entry must have empty hash and size, got {row!r}")
                continue

            if rec_path not in names:
                errors.append(f"RECORD references missing archive member: {rec_path}")
                continue

            data = zf.read(rec_path)
            actual_hash = record_hash(data)
            actual_size = str(len(data))
            if rec_hash != actual_hash:
                errors.append(
                    f"RECORD hash mismatch for {rec_path}: expected {actual_hash}, got {rec_hash}"
                )
            if rec_size != actual_size:
                errors.append(
                    f"RECORD size mismatch for {rec_path}: expected {actual_size}, got {rec_size}"
                )

        missing_from_record = set(names) - recorded_paths
        for missing in sorted(missing_from_record):
            errors.append(f"archive member missing from RECORD: {missing}")

    return errors


def _check_pyproject_package(
    *,
    pyproject_path: Path,
    expected_name: str,
    expected_version: str,
    expected_deps: list[str],
    errors: list[str],
) -> None:
    if not pyproject_path.is_file():
        errors.append(f"missing {pyproject_path}")
        return
    data = read_pyproject(pyproject_path)
    project = data.get("project")
    if not isinstance(project, dict):
        errors.append(f"{pyproject_path}: missing [project] table")
        return

    rel = pyproject_path.as_posix()
    name = project.get("name")
    if name != expected_name:
        errors.append(f"{rel}: expected name {expected_name!r}, got {name!r}")

    version = project.get("version")
    if version != expected_version:
        errors.append(
            f"version mismatch: crates/tear-cli/Cargo.toml has {expected_version!r}, "
            f"{rel} has {version!r}"
        )

    license_val = _extract_license(project.get("license"))
    if license_val != "MIT":
        errors.append(f"{rel}: expected license 'MIT', got {license_val!r}")

    req_py = project.get("requires-python")
    if req_py != ">=3.11":
        errors.append(f"{rel}: expected requires-python '>=3.11', got {req_py!r}")

    deps = list(project.get("dependencies", []))
    if deps != expected_deps:
        errors.append(f"{rel}: expected dependencies {expected_deps!r}, got {deps!r}")


def check_consistency(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Validate version alignment across Python packages and ensure no .whl files are in git."""
    errors: list[str] = []
    try:
        cargo_version = read_cargo_version(repo_root)
    except Exception as exc:
        return [str(exc)]

    try:
        assert_valid_version(cargo_version)
    except ValueError as exc:
        errors.append(str(exc))

    if not (repo_root / "LICENSE").is_file():
        errors.append("missing LICENSE at repository root")

    _check_pyproject_package(
        pyproject_path=repo_root / "python" / "pyproject.toml",
        expected_name="tear",
        expected_version=cargo_version,
        expected_deps=[
            f"tear-pbt=={cargo_version}",
            f"tear-host=={cargo_version}",
            f"tear-cli=={cargo_version}",
        ],
        errors=errors,
    )
    _check_pyproject_package(
        pyproject_path=repo_root / "python" / "cli" / "pyproject.toml",
        expected_name="tear-cli",
        expected_version=cargo_version,
        expected_deps=[],
        errors=errors,
    )
    _check_pyproject_package(
        pyproject_path=repo_root / "pbt" / "python" / "pyproject.toml",
        expected_name="tear-pbt",
        expected_version=cargo_version,
        expected_deps=[],
        errors=errors,
    )

    host_pyproject = repo_root / "hosts" / "python" / "pyproject.toml"
    if host_pyproject.is_file():
        _check_pyproject_package(
            pyproject_path=host_pyproject,
            expected_name="tear-host",
            expected_version=cargo_version,
            expected_deps=[],
            errors=errors,
        )

    # Ensure no built wheels are tracked in git.
    if (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "ls-files", "*.whl"],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            errors.append(
                "could not verify tracked wheels: `git` executable not found in PATH "
                f"(repository contains {repo_root / '.git'})"
            )
        else:
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                errors.append(
                    f"could not verify tracked wheels: `git ls-files` exited with {proc.returncode}"
                    + (f": {detail}" if detail else "")
                )
            else:
                tracked_wheels = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
                for whl in tracked_wheels:
                    errors.append(f"built wheel must not be committed in git: {whl}")

    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate tear Python package version alignment and git hygiene."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate Python package versions against crates/tear-cli/Cargo.toml",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)

    if not args.check:
        parser.print_help()
        return 2

    errors = check_consistency(args.repo_root)
    if errors:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1

    version = read_cargo_version(args.repo_root)
    print(f"python packaging consistency ok (version {version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
