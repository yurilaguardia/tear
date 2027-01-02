#!/usr/bin/env python3
"""Build all four tear Python wheels for macOS arm64 (Apple Silicon).

Produces into --out-dir (default: python/dist/macos-arm64):
  - tear-<ver>-py3-none-any.whl
  - tear_host-<ver>-py3-none-any.whl
  - tear_pbt-<ver>-py3-none-macosx_11_0_arm64.whl
  - tear_cli-<ver>-py3-none-macosx_11_0_arm64.whl

Requires only Python >= 3.11 stdlib, Rust 1.98.1, and Apple Command Line Tools
(clang, lipo, otool).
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
MACOSX_DEPLOYMENT_TARGET = "11.0"
PLATFORM_TAG = "macosx_11_0_arm64"
RUST_TARGET = "aarch64-apple-darwin"

_OTOOL_LIB_RE = re.compile(r"^\s+(\S+)\s+\(compatibility version\b")
_ALLOWED_MACOS_PREFIXES = ("/usr/lib/", "/System/Library/")


def parse_lipo_archs(output: str) -> list[str]:
    """Parse architectures from `lipo -archs <path>` output."""
    return [tok for tok in output.strip().split() if tok]


def verify_macos_arm64_arch(
    binary_path: Path,
    *,
    lipo_output: str | None = None,
) -> list[str]:
    """Verify via `lipo -archs` that binary_path contains an arm64 slice."""
    if lipo_output is None:
        proc = subprocess.run(
            ["lipo", "-archs", str(binary_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"lipo -archs failed on {binary_path}: {detail}")
        lipo_output = proc.stdout

    archs = parse_lipo_archs(lipo_output)
    if "arm64" not in archs:
        raise RuntimeError(
            f"{binary_path} architecture is {archs!r}, expected 'arm64'"
        )
    return archs


def parse_otool_libs(output: str) -> list[str]:
    """Parse linked dynamic library paths from `otool -L <path>` output."""
    libs: list[str] = []
    lines = output.splitlines()
    for line in lines[1:]:
        match = _OTOOL_LIB_RE.match(line)
        if match:
            libs.append(match.group(1))
    return libs


def verify_macos_system_libs(
    binary_path: Path,
    *,
    otool_output: str | None = None,
) -> list[str]:
    """Verify via `otool -L` that only Apple system libraries (and self install_name) are linked."""
    if otool_output is None:
        proc = subprocess.run(
            ["otool", "-L", str(binary_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"otool -L failed on {binary_path}: {detail}")
        otool_output = proc.stdout

    libs = parse_otool_libs(otool_output)
    self_rpath = f"@rpath/{binary_path.name}"
    disallowed = [
        lib
        for lib in libs
        if not lib.startswith(_ALLOWED_MACOS_PREFIXES) and lib != self_rpath
    ]
    if disallowed:
        raise RuntimeError(
            f"{binary_path} links non-system dynamic libraries: {', '.join(disallowed)}"
        )
    return libs


def preflight_macos_tools(*, need_rust: bool = True, need_inspect: bool = True) -> None:
    """Verify required macOS build and inspection tools are available."""
    missing: list[str] = []

    if need_rust:
        if shutil.which("clang") is None:
            missing.append("clang (install Xcode Command Line Tools: xcode-select --install)")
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
                    f"(install with: rustup toolchain install {RUST_TOOLCHAIN} --profile minimal "
                    f"--target {RUST_TARGET})"
                )

    if need_inspect:
        for tool in ("lipo", "otool"):
            if shutil.which(tool) is None:
                missing.append(f"{tool} (install Xcode Command Line Tools: xcode-select --install)")

    if missing:
        bullet_list = "\n  - ".join(missing)
        raise RuntimeError(f"missing required macOS build tools:\n  - {bullet_list}")


def _build_tear_cli(repo_root: Path, env: dict[str, str]) -> Path:
    base_target = Path(
        env.get("CARGO_TARGET_DIR", str(repo_root / "target" / "python-wheels-macos-arm64"))
    )
    build_env = dict(env)
    build_env["CARGO_TARGET_DIR"] = str(base_target)

    cmd = [
        "cargo",
        "build",
        "--release",
        "-p",
        "tear-cli",
        "--target",
        RUST_TARGET,
    ]
    proc = subprocess.run(cmd, cwd=repo_root, env=build_env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build failed for tear-cli (exit {proc.returncode})")

    binary = base_target / RUST_TARGET / "release" / "tear"
    if not binary.is_file():
        raise FileNotFoundError(f"expected built tear binary at {binary}")
    return binary


def _build_pbt_dylib(repo_root: Path, staging_dir: Path, env: dict[str, str]) -> Path:
    out_lib = staging_dir / "libtear_pbt_ffi.dylib"
    script = repo_root / "pbt" / "python" / "scripts" / "build_core.py"
    cmd = [
        sys.executable,
        str(script),
        "--target",
        RUST_TARGET,
        "--output",
        str(out_lib),
    ]
    proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"build_core.py failed (exit {proc.returncode})")
    if not out_lib.is_file():
        raise FileNotFoundError(f"expected built dylib at {out_lib}")
    return out_lib


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build tear Python wheels for macOS arm64 (macosx_11_0_arm64)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory for built wheels (default: python/dist/macos-arm64)",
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
        help="Prebuilt libtear_pbt_ffi.dylib (skips building crates/tear-pbt-ffi)",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Do not invoke cargo; requires both --tear-bin and --pbt-lib",
    )
    parser.add_argument(
        "--skip-binary-checks",
        action="store_true",
        help="Skip lipo/otool/--version checks (for synthetic unit tests only)",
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
        else repo_root / "python" / "dist" / "macos-arm64"
    )

    if args.skip_build and (args.tear_bin is None or args.pbt_lib is None):
        print("error: --skip-build requires both --tear-bin and --pbt-lib", file=sys.stderr)
        return 2

    need_rust = args.tear_bin is None or args.pbt_lib is None
    if need_rust and sys.platform != "darwin":
        print(
            "error: build_macos_arm64.py requires macOS unless --tear-bin and --pbt-lib are supplied",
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
        preflight_macos_tools(need_rust=need_rust, need_inspect=not args.skip_binary_checks)

        build_env = dict(os.environ)
        build_env["RUSTUP_TOOLCHAIN"] = RUST_TOOLCHAIN
        build_env["MACOSX_DEPLOYMENT_TARGET"] = MACOSX_DEPLOYMENT_TARGET

        with tempfile.TemporaryDirectory(prefix="tear-macos-wheels-") as tmp:
            staging_dir = Path(tmp)

            tear_bin = (
                args.tear_bin.resolve()
                if args.tear_bin is not None
                else _build_tear_cli(repo_root, build_env)
            )
            pbt_lib = (
                args.pbt_lib.resolve()
                if args.pbt_lib is not None
                else _build_pbt_dylib(repo_root, staging_dir, build_env)
            )

            if not args.skip_binary_checks:
                verify_macos_arm64_arch(tear_bin)
                verify_macos_arm64_arch(pbt_lib)
                verify_macos_system_libs(tear_bin)
                verify_macos_system_libs(pbt_lib)
                verify_tear_binary_version(tear_bin, version)
                if sys.platform == "darwin" and platform.machine().lower() == "arm64":
                    verify_pbt_lib_abi(pbt_lib)

            built_wheels = [
                build_meta_wheel(repo_root, out_dir),
                build_host_wheel(repo_root, out_dir),
                build_pbt_wheel(
                    repo_root,
                    out_dir,
                    platform_tag=PLATFORM_TAG,
                    native_lib_path=pbt_lib,
                    native_lib_name="libtear_pbt_ffi.dylib",
                ),
                build_cli_wheel(
                    repo_root,
                    out_dir,
                    platform_tag=PLATFORM_TAG,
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

    print(
        f"Built {len(built_wheels)} macOS arm64 wheels for tear {version} "
        f"(deployment target: macOS {MACOSX_DEPLOYMENT_TARGET}+, tag: {PLATFORM_TAG}):"
    )
    for whl in built_wheels:
        tag = whl.stem.split("-", 2)[2]
        size = format_size(whl.stat().st_size)
        print(f"  {whl.name}  ({size}, {tag})")
    print(f"Output directory: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
