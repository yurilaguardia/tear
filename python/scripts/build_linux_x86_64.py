#!/usr/bin/env python3
"""Build all four tear Python wheels for Linux x86_64.

Designed to run on a clean x86_64 Ubuntu machine (e.g. Ubuntu 22.04 / 24.04)
with only Python >= 3.11, Rust 1.98.1, and `build-essential` (`cc` + `readelf`).

Produces into --out-dir (default: python/dist/linux-x86_64):
  - tear-<ver>-py3-none-any.whl
  - tear_host-<ver>-py3-none-any.whl
  - tear_pbt-<ver>-py3-none-manylinux_<X>_<Y>_x86_64.whl
  - tear_cli-<ver>-py3-none-manylinux_<X>_<Y>_x86_64.whl
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _wheel_builder import (  # noqa: E402
    DEFAULT_REPO_ROOT,
    build_cli_wheel,
    build_host_wheel,
    build_meta_wheel,
    build_pbt_wheel,
    check_consistency,
    format_size,
    read_cargo_version,
    verify_pbt_lib_abi,
    verify_tear_binary_version,
    verify_wheel,
)

RUST_TOOLCHAIN = "1.98.1"
MIN_GLIBC_VERSION = (2, 17)

# PEP 600 / manylinux baseline system libraries allowed on Linux x86_64.
ALLOWED_MANYLINUX_LIBS = frozenset(
    {
        "libc.so.6",
        "libm.so.6",
        "libdl.so.2",
        "libpthread.so.0",
        "librt.so.1",
        "libgcc_s.so.1",
        "ld-linux-x86-64.so.2",
    }
)

_MACHINE_RE = re.compile(r"^\s*Machine:\s*(.+?)\s*$", re.MULTILINE)
_NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
_GLIBC_VER_RE = re.compile(r"\bGLIBC_(\d+)\.(\d+)(?:\.\d+)?\b")
_PLATFORM_TAG_RE = re.compile(r"^manylinux_\d+_\d+_x86_64$")


def parse_elf_machine(readelf_header_output: str) -> str:
    """Extract the Machine field from `readelf -h` output."""
    match = _MACHINE_RE.search(readelf_header_output)
    if match is None:
        raise RuntimeError("could not find 'Machine:' header in readelf -h output")
    return match.group(1)


def verify_elf_x86_64(
    binary_path: Path,
    *,
    readelf_output: str | None = None,
) -> str:
    """Verify via `readelf -h` that binary_path is an x86-64 ELF binary."""
    if readelf_output is None:
        proc = subprocess.run(
            ["readelf", "-W", "-h", str(binary_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"readelf -h failed on {binary_path}: {detail}")
        readelf_output = proc.stdout

    machine = parse_elf_machine(readelf_output)
    norm = machine.lower()
    if "x86-64" not in norm and "x86_64" not in norm:
        raise RuntimeError(
            f"{binary_path} ELF machine is {machine!r}, expected x86-64"
        )
    return machine


def parse_elf_needed_libs(readelf_dynamic_output: str) -> list[str]:
    """Extract DT_NEEDED shared library sonames from `readelf -d` output."""
    return _NEEDED_RE.findall(readelf_dynamic_output)


def verify_manylinux_deps(
    binary_path: Path,
    *,
    readelf_output: str | None = None,
    allowed_libs: frozenset[str] = ALLOWED_MANYLINUX_LIBS,
) -> list[str]:
    """Verify via `readelf -d` that only PEP 600 baseline libraries are linked."""
    if readelf_output is None:
        proc = subprocess.run(
            ["readelf", "-W", "-d", str(binary_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"readelf -d failed on {binary_path}: {detail}")
        readelf_output = proc.stdout

    needed = parse_elf_needed_libs(readelf_output)
    disallowed = [lib for lib in needed if lib not in allowed_libs]
    if disallowed:
        raise RuntimeError(
            f"{binary_path} links disallowed shared libraries for manylinux: "
            f"{', '.join(disallowed)}"
        )
    return needed


def parse_elf_glibc_version(readelf_version_output: str) -> tuple[int, int] | None:
    """Parse the highest required GLIBC_<major>.<minor> version from `readelf -V` output."""
    # Prefer the `.gnu.version_r` (Version needs) section when present.
    search_text = readelf_version_output
    needs_marker = re.search(
        r"Version needs section '\.gnu\.version_r'.*",
        readelf_version_output,
    )
    if needs_marker is not None:
        tail = readelf_version_output[needs_marker.start() :]
        next_section = re.search(r"\nVersion \w+ section '", tail[1:])
        search_text = tail[: next_section.start() + 1] if next_section else tail

    versions = [
        (int(major), int(minor))
        for major, minor in _GLIBC_VER_RE.findall(search_text)
    ]
    if not versions and search_text is not readelf_version_output:
        versions = [
            (int(major), int(minor))
            for major, minor in _GLIBC_VER_RE.findall(readelf_version_output)
        ]
    return max(versions) if versions else None


def detect_elf_glibc_version(binary_path: Path) -> tuple[int, int] | None:
    """Run `readelf --version-info` on binary_path and return its highest GLIBC version."""
    proc = subprocess.run(
        ["readelf", "-W", "--version-info", str(binary_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"readelf --version-info failed on {binary_path}: {detail}")
    return parse_elf_glibc_version(proc.stdout)


def compute_manylinux_tag(
    glibc_versions: Sequence[tuple[int, int] | None],
    *,
    floor: tuple[int, int] = MIN_GLIBC_VERSION,
) -> tuple[str, tuple[int, int]]:
    """Compute the honest PEP 600 platform tag from detected GLIBC versions."""
    candidates = [floor, *(v for v in glibc_versions if v is not None)]
    effective = max(candidates)
    tag = f"manylinux_{effective[0]}_{effective[1]}_x86_64"
    return tag, effective


def describe_ubuntu_compat(glibc_version: tuple[int, int]) -> str:
    """Return a concise human-readable glibc / Ubuntu compatibility summary."""
    major, minor = glibc_version
    if glibc_version <= (2, 27):
        ubuntu = "Ubuntu 18.04+"
    elif glibc_version <= (2, 31):
        ubuntu = "Ubuntu 20.04+"
    elif glibc_version <= (2, 35):
        ubuntu = "Ubuntu 22.04+"
    elif glibc_version <= (2, 39):
        ubuntu = "Ubuntu 24.04+"
    else:
        return f"glibc {major}.{minor}+"
    return f"glibc {major}.{minor}+ ({ubuntu})"


def preflight_linux_tools(*, need_rust: bool = True, need_inspect: bool = True) -> None:
    """Verify required Linux toolchain binaries exist, with actionable install hints."""
    missing: list[str] = []

    if need_rust:
        if shutil.which("cc") is None:
            missing.append("cc (install with: sudo apt-get update && sudo apt-get install -y build-essential)")
        env = dict(os.environ)
        env["RUSTUP_TOOLCHAIN"] = RUST_TOOLCHAIN
        for tool in ("rustc", "cargo"):
            proc = subprocess.run(
                [tool, "--version"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                missing.append(
                    f"{tool} {RUST_TOOLCHAIN} "
                    f"(install with: rustup toolchain install {RUST_TOOLCHAIN} --profile minimal)"
                )

    if need_inspect and shutil.which("readelf") is None:
        missing.append(
            "readelf (install with: sudo apt-get update && sudo apt-get install -y build-essential)"
        )

    if missing:
        bullet_list = "\n  - ".join(missing)
        raise RuntimeError(f"missing required Linux build tools:\n  - {bullet_list}")


def _build_tear_cli(repo_root: Path, env: dict[str, str]) -> Path:
    target_dir = Path(
        env.get("CARGO_TARGET_DIR", str(repo_root / "target" / "python-wheels-linux-x86_64"))
    )
    build_env = dict(env)
    build_env["CARGO_TARGET_DIR"] = str(target_dir)

    cmd = ["cargo", "build", "--release", "-p", "tear-cli"]
    proc = subprocess.run(cmd, cwd=repo_root, env=build_env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build failed for tear-cli (exit {proc.returncode})")

    binary = target_dir / "release" / "tear"
    if not binary.is_file():
        raise FileNotFoundError(f"expected built tear binary at {binary}")
    return binary


def _build_pbt_so(repo_root: Path, staging_dir: Path, env: dict[str, str]) -> Path:
    out_lib = staging_dir / "libtear_pbt_ffi.so"
    script = repo_root / "pbt" / "python" / "scripts" / "build_core.py"
    cmd = [
        sys.executable,
        str(script),
        "--output",
        str(out_lib),
    ]
    proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"build_core.py failed (exit {proc.returncode})")
    if not out_lib.is_file():
        raise FileNotFoundError(f"expected built shared library at {out_lib}")
    return out_lib


def _parse_glibc_from_tag(platform_tag: str) -> tuple[int, int] | None:
    match = re.match(r"^manylinux_(\d+)_(\d+)_x86_64$", platform_tag)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    return None


def validate_platform_tag_override(
    platform_tag: str,
    required_glibc: tuple[int, int],
) -> None:
    """Reject an unversioned or too-low --platform-tag for required_glibc."""
    min_tag = f"manylinux_{required_glibc[0]}_{required_glibc[1]}_x86_64"
    override_glibc = _parse_glibc_from_tag(platform_tag)
    if override_glibc is None:
        raise RuntimeError(
            f"--platform-tag {platform_tag!r} omits a glibc compatibility floor; "
            f"Linux wheels must use a versioned manylinux_<major>_<minor>_x86_64 tag "
            f"at or above glibc {required_glibc[0]}.{required_glibc[1]} "
            f"(minimum valid tag: {min_tag})"
        )
    if override_glibc < required_glibc:
        raise RuntimeError(
            f"--platform-tag {platform_tag!r} claims glibc {override_glibc[0]}.{override_glibc[1]}, "
            f"but binaries require at least glibc {required_glibc[0]}.{required_glibc[1]} "
            f"(minimum valid tag: {min_tag})"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build tear Python wheels for Linux x86_64 (PEP 600 manylinux)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory for built wheels (default: python/dist/linux-x86_64)",
    )
    parser.add_argument(
        "--platform-tag",
        default=None,
        help="Override PEP 600 platform tag (e.g. manylinux_2_35_x86_64)",
    )
    parser.add_argument(
        "--tear-bin",
        type=Path,
        default=None,
        help="Prebuilt tear CLI binary (skips building crates/tear-cli)",
    )
    parser.add_argument(
        "--pbt-lib",
        type=Path,
        default=None,
        help="Prebuilt libtear_pbt_ffi.so (skips building crates/tear-pbt-ffi)",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Do not invoke cargo; requires both --tear-bin and --pbt-lib",
    )
    parser.add_argument(
        "--skip-binary-checks",
        action="store_true",
        help="Skip readelf/--version checks (for synthetic unit tests only)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else repo_root / "python" / "dist" / "linux-x86_64"
    )

    if args.skip_build and (args.tear_bin is None or args.pbt_lib is None):
        print("error: --skip-build requires both --tear-bin and --pbt-lib", file=sys.stderr)
        return 2

    if args.platform_tag is not None and not _PLATFORM_TAG_RE.match(args.platform_tag):
        print(
            f"error: invalid --platform-tag {args.platform_tag!r}; "
            "Linux wheels must use a versioned manylinux_<major>_<minor>_x86_64 tag "
            "(unversioned tags such as linux_x86_64 omit the glibc compatibility floor)",
            file=sys.stderr,
        )
        return 2

    need_rust = args.tear_bin is None or args.pbt_lib is None
    if need_rust:
        machine = platform.machine().lower()
        if not sys.platform.startswith("linux") or machine not in ("x86_64", "amd64"):
            print(
                f"error: build_linux_x86_64.py requires Linux x86_64 (found {sys.platform}/{machine}) "
                "unless --tear-bin and --pbt-lib are supplied",
                file=sys.stderr,
            )
            return 1

    consistency_errors = check_consistency(repo_root)
    if consistency_errors:
        for err in consistency_errors:
            print(f"error: {err}", file=sys.stderr)
        return 1

    version = read_cargo_version(repo_root)

    try:
        preflight_linux_tools(need_rust=need_rust, need_inspect=not args.skip_binary_checks)

        build_env = dict(os.environ)
        build_env["RUSTUP_TOOLCHAIN"] = RUST_TOOLCHAIN

        with tempfile.TemporaryDirectory(prefix="tear-linux-wheels-") as tmp:
            staging_dir = Path(tmp)

            tear_bin = (
                args.tear_bin.resolve()
                if args.tear_bin is not None
                else _build_tear_cli(repo_root, build_env)
            )
            pbt_lib = (
                args.pbt_lib.resolve()
                if args.pbt_lib is not None
                else _build_pbt_so(repo_root, staging_dir, build_env)
            )

            detected_glibc: tuple[int, int] | None = None
            if not args.skip_binary_checks:
                verify_elf_x86_64(tear_bin)
                verify_elf_x86_64(pbt_lib)
                verify_manylinux_deps(tear_bin)
                verify_manylinux_deps(pbt_lib)
                verify_tear_binary_version(tear_bin, version)
                if sys.platform.startswith("linux") and platform.machine().lower() in (
                    "x86_64",
                    "amd64",
                ):
                    verify_pbt_lib_abi(pbt_lib)

                tear_glibc = detect_elf_glibc_version(tear_bin)
                pbt_glibc = detect_elf_glibc_version(pbt_lib)
                auto_tag, detected_glibc = compute_manylinux_tag([tear_glibc, pbt_glibc])
                if args.platform_tag is not None:
                    validate_platform_tag_override(args.platform_tag, detected_glibc)
                    platform_tag = args.platform_tag
                    override_glibc = _parse_glibc_from_tag(platform_tag)
                    if override_glibc is not None:
                        detected_glibc = max(detected_glibc, override_glibc)
                else:
                    platform_tag = auto_tag
            else:
                platform_tag = args.platform_tag or compute_manylinux_tag([])[0]
                detected_glibc = _parse_glibc_from_tag(platform_tag)

            built_wheels = [
                build_meta_wheel(repo_root, out_dir),
                build_host_wheel(repo_root, out_dir),
                build_pbt_wheel(
                    repo_root,
                    out_dir,
                    platform_tag=platform_tag,
                    native_lib_path=pbt_lib,
                    native_lib_name="libtear_pbt_ffi.so",
                ),
                build_cli_wheel(
                    repo_root,
                    out_dir,
                    platform_tag=platform_tag,
                    tear_bin_path=tear_bin,
                    binary_name="tear",
                ),
            ]

            for whl in built_wheels:
                whl_errors = verify_wheel(whl)
                if whl_errors:
                    detail = "\n  - ".join(whl_errors)
                    raise RuntimeError(f"wheel verification failed for {whl.name}:\n  - {detail}")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    compat = describe_ubuntu_compat(detected_glibc) if detected_glibc else platform_tag
    print(
        f"Built {len(built_wheels)} Linux x86_64 wheels for tear {version} "
        f"(tag: {platform_tag}, target: {compat}):"
    )
    for whl in built_wheels:
        tag = whl.stem.split("-", 2)[2]
        size = format_size(whl.stat().st_size)
        print(f"  {whl.name}  ({size}, {tag})")
    print(f"Output directory: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
