#!/usr/bin/env python3
"""Builds the tear-pbt-core shared library for Python (crates/tear-pbt-ffi).

Usage:
    python3 pbt/python/scripts/build_core.py          # build and write the host library
    python3 pbt/python/scripts/build_core.py --check  # rebuild and fail if it differs
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

RUST_TOOLCHAIN = "1.98.1"


def host_lib_name() -> str:
    if sys.platform == "darwin":
        return "libtear_pbt_ffi.dylib"
    if sys.platform == "win32":
        return "tear_pbt_ffi.dll"
    return "libtear_pbt_ffi.so"


def lib_name_for_target(target: str | None) -> str:
    if target is None:
        return host_lib_name()
    if "apple-darwin" in target:
        return "libtear_pbt_ffi.dylib"
    if "windows" in target:
        return "tear_pbt_ffi.dll"
    return "libtear_pbt_ffi.so"


def run_capture(cmd: list[str], env: dict[str, str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or f"exit status {proc.returncode}"
        raise RuntimeError(f"command failed ({' '.join(cmd)}): {msg}")
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build tear-pbt-ffi cdylib for tear-pbt Python")
    parser.add_argument("--check", action="store_true", help="rebuild and fail if the output file differs")
    parser.add_argument("--target", default=None, help="optional Rust target triple")
    parser.add_argument("--output", type=Path, default=None, help="override destination library path")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[2]
    lib_name = lib_name_for_target(args.target)
    dest = args.output if args.output is not None else (script_dir.parent / "src" / "tear_pbt" / "_core" / lib_name)

    env = dict(os.environ)
    env["RUSTUP_TOOLCHAIN"] = RUST_TOOLCHAIN

    try:
        version_out = run_capture(["rustc", "-vV"], env=env)
    except (OSError, RuntimeError) as exc:
        print(
            f"build_core needs Rust {RUST_TOOLCHAIN} "
            f"(rustup toolchain install {RUST_TOOLCHAIN} --profile minimal): {exc}",
            file=sys.stderr,
        )
        return 1

    match = re.search(r"commit-hash: ([0-9a-f]+)", version_out)
    if match is None:
        print(f"build_core could not parse rustc commit hash:\n{version_out}", file=sys.stderr)
        return 1
    commit_hash = match.group(1)

    sysroot = run_capture(["rustc", "--print", "sysroot"], env=env).strip()
    cargo_home = env.get("CARGO_HOME", str(Path.home() / ".cargo"))
    remap_flags = [
        f"--remap-path-prefix={Path(sysroot) / 'lib' / 'rustlib' / 'src' / 'rust'}=/rustc/{commit_hash}",
        f"--remap-path-prefix={cargo_home}=/cargo",
        f"--remap-path-prefix={repo_root}=/tear",
    ]
    link_args: list[str] = []
    if lib_name.endswith(".dylib"):
        link_args.extend(
            [
                f"-Clink-arg=-Wl,-install_name,@rpath/{lib_name}",
                "-Clink-arg=-Wl,-reproducible",
                "-Clink-arg=-Wl,-S",
            ]
        )
    elif lib_name.endswith(".so"):
        link_args.extend(
            [
                f"-Clink-arg=-Wl,-soname,{lib_name}",
                "-Clink-arg=-Wl,--build-id=none",
                "-Clink-arg=-Wl,--strip-debug",
            ]
        )

    base_target_dir = Path(env.get("CARGO_TARGET_DIR", str(repo_root / "target")))
    target_dir = base_target_dir / "pbt-python-ffi"

    build_env = dict(env)
    build_env["CARGO_TARGET_DIR"] = str(target_dir)
    build_env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(remap_flags)

    cmd = ["cargo", "rustc", "-q", "-p", "tear-pbt-ffi", "--profile", "ffi", "--crate-type", "cdylib"]
    if args.target is not None:
        cmd.extend(["--target", args.target])
    if link_args:
        cmd.append("--")
        cmd.extend(link_args)

    proc = subprocess.run(cmd, cwd=repo_root, env=build_env)
    if proc.returncode != 0:
        return proc.returncode

    if args.target is not None:
        built = target_dir / args.target / "ffi" / lib_name
    else:
        built = target_dir / "ffi" / lib_name

    if not built.is_file():
        print(f"expected built library at {built}", file=sys.stderr)
        return 1

    built_bytes = built.read_bytes()
    size_kib = len(built_bytes) / 1024.0
    print(f"{lib_name} (Rust {RUST_TOOLCHAIN}): {size_kib:.1f} KiB")

    if args.check:
        if not dest.is_file():
            print(
                f"{dest.relative_to(repo_root) if dest.is_relative_to(repo_root) else dest} is missing: "
                "run python3 pbt/python/scripts/build_core.py",
                file=sys.stderr,
            )
            return 1
        if dest.read_bytes() != built_bytes:
            print(
                f"{dest.relative_to(repo_root) if dest.is_relative_to(repo_root) else dest} is out of date: "
                "run python3 pbt/python/scripts/build_core.py",
                file=sys.stderr,
            )
            return 1
        print(f"{dest.relative_to(repo_root) if dest.is_relative_to(repo_root) else dest} is up to date")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copyfile(built, tmp)
    tmp.replace(dest)
    rel = dest.relative_to(repo_root) if dest.is_relative_to(repo_root) else dest
    print(f"wrote {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
