"""Unit tests for the stdlib-only PEP 427 wheel builder and platform build scripts."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import venv
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "python" / "scripts"
CLI_SRC_DIR = REPO_ROOT / "python" / "cli" / "src"

for _p in (str(SCRIPTS_DIR), str(CLI_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _wheel_builder as wb  # noqa: E402
import build_linux_x86_64 as linux_builder  # noqa: E402
import build_macos_arm64 as macos_builder  # noqa: E402
import tear_cli  # noqa: E402


# ---------------------------------------------------------------------------
# Realistic readelf / lipo / otool fixtures
# ---------------------------------------------------------------------------

READELF_HEADER_X86_64 = """\
ELF Header:
  Magic:   7f 45 4c 46 02 01 01 00 00 00 00 00 00 00 00 00
  Class:                             ELF64
  Data:                              2's complement, little endian
  Version:                           1 (current)
  OS/ABI:                            UNIX - System V
  ABI Version:                       0
  Type:                              DYN (Position-Independent Executable file)
  Machine:                           Advanced Micro Devices X86-64
  Version:                           0x1
"""

READELF_HEADER_AARCH64 = """\
ELF Header:
  Class:                             ELF64
  Type:                              DYN (Shared object file)
  Machine:                           AArch64
"""

READELF_DYNAMIC_ALLOWED = """\
Dynamic section at offset 0x2d80 contains 26 entries:
  Tag        Type                         Name/Value
 0x0000000000000001 (NEEDED)             Shared library: [libgcc_s.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libm.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [ld-linux-x86-64.so.2]
 0x000000000000000e (SONAME)             Library soname: [libtear_pbt_ffi.so]
"""

READELF_DYNAMIC_DISALLOWED = """\
Dynamic section at offset 0x2d80 contains 26 entries:
  Tag        Type                         Name/Value
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libssl.so.3]
 0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]
"""

READELF_VERSION_UBUNTU_2004 = """\
Version symbols section '.gnu.version' contains 12 entries:
 Addr: 0x0000000000001000  Offset: 0x001000  Link: 5 (.dynsym)
  000:   0 (*local*)       2 (GLIBC_2.2.5)   3 (GLIBC_2.31)

Version needs section '.gnu.version_r' contains 2 entries:
 Addr: 0x0000000000001100  Offset: 0x001100  Link: 6 (.dynstr)
  000000: Version: 1  File: libc.so.6  Cnt: 4
  0x0010:   Name: GLIBC_2.31  Flags: none  Version: 7
  0x0020:   Name: GLIBC_2.28  Flags: none  Version: 6
  0x0030:   Name: GLIBC_2.14  Flags: none  Version: 5
  0x0040:   Name: GLIBC_2.2.5  Flags: none  Version: 4
  0x0050: Version: 1  File: libgcc_s.so.1  Cnt: 1
  0x0060:   Name: GCC_3.3  Flags: none  Version: 3
"""

READELF_VERSION_UBUNTU_2204 = """\
Version needs section '.gnu.version_r' contains 1 entry:
 Addr: 0x0000000000001100  Offset: 0x001100  Link: 6 (.dynstr)
  000000: Version: 1  File: libc.so.6  Cnt: 5
  0x0010:   Name: GLIBC_2.35  Flags: none  Version: 8
  0x0020:   Name: GLIBC_2.34  Flags: none  Version: 7
  0x0030:   Name: GLIBC_2.33  Flags: none  Version: 6
  0x0040:   Name: GLIBC_2.4  Flags: none  Version: 5
  0x0050:   Name: GLIBC_2.2.5  Flags: none  Version: 4
"""

READELF_VERSION_UBUNTU_2404 = """\
Version needs section '.gnu.version_r' contains 1 entry:
 Addr: 0x0000000000001100  Offset: 0x001100  Link: 6 (.dynstr)
  000000: Version: 1  File: libc.so.6  Cnt: 4
  0x0010:   Name: GLIBC_2.39  Flags: none  Version: 9
  0x0020:   Name: GLIBC_2.38  Flags: none  Version: 8
  0x0030:   Name: GLIBC_2.34  Flags: none  Version: 7
  0x0040:   Name: GLIBC_2.2.5  Flags: none  Version: 6
"""

READELF_VERSION_OLD_GLIBC = """\
Version needs section '.gnu.version_r' contains 1 entry:
  000000: Version: 1  File: libc.so.6  Cnt: 2
  0x0010:   Name: GLIBC_2.14  Flags: none  Version: 3
  0x0020:   Name: GLIBC_2.2.5  Flags: none  Version: 2
"""

OTOOL_VALID_DYLIB = """\
libtear_pbt_ffi.dylib:
\t@rpath/libtear_pbt_ffi.dylib (compatibility version 0.0.0, current version 0.0.0)
\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)
\t/usr/lib/libiconv.2.dylib (compatibility version 7.0.0, current version 7.0.0)
\t/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation (compatibility version 150.0.0, current version 3038.1.0)
"""

OTOOL_HOMEBREW_LEAK = """\
tear:
\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)
\t/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib (compatibility version 3.0.0, current version 3.0.0)
"""


# ---------------------------------------------------------------------------
# Helpers for building a self-contained synthetic repo
# ---------------------------------------------------------------------------


def _make_synthetic_repo(root: Path, version: str = "0.4.0") -> Path:
    """Create a minimal repo layout containing all four Python distributions."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text("MIT License\n\nCopyright (c) 2026 Anomaly\n", encoding="utf-8")

    # crates/tear-cli/Cargo.toml
    cargo_toml = root / "crates" / "tear-cli" / "Cargo.toml"
    cargo_toml.parent.mkdir(parents=True, exist_ok=True)
    cargo_toml.write_text(
        f'[package]\nname = "tear-cli"\nversion = "{version}"\nlicense = "MIT"\n',
        encoding="utf-8",
    )

    # python/ (meta-package tear)
    meta_toml = root / "python" / "pyproject.toml"
    meta_toml.parent.mkdir(parents=True, exist_ok=True)
    meta_toml.write_text(
        f"""\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "tear"
version = "{version}"
description = "Deterministic testing meta-package"
license = "MIT"
requires-python = ">=3.11"
dependencies = [
    "tear-pbt=={version}",
    "tear-host=={version}",
    "tear-cli=={version}",
]
""",
        encoding="utf-8",
    )
    (root / "python" / "README.md").write_text("# tear\n\nMeta package.\n", encoding="utf-8")

    # python/cli/ (tear-cli) — copy the real tear_cli sources!
    cli_toml = root / "python" / "cli" / "pyproject.toml"
    cli_toml.parent.mkdir(parents=True, exist_ok=True)
    cli_toml.write_text(
        f"""\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "tear-cli"
version = "{version}"
description = "Prebuilt native tear CLI binary"
license = "MIT"
requires-python = ">=3.11"
dependencies = []
""",
        encoding="utf-8",
    )
    shutil.copytree(REPO_ROOT / "python" / "cli" / "src", root / "python" / "cli" / "src")

    # pbt/python/ (tear-pbt) with stray foreign libs and caches to prove exclusion
    pbt_dir = root / "pbt" / "python"
    (pbt_dir / "src" / "tear_pbt" / "_core").mkdir(parents=True, exist_ok=True)
    (pbt_dir / "pyproject.toml").write_text(
        f"""\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "tear-pbt"
version = "{version}"
description = "Property-based testing engine for Python"
readme = "README.md"
license = "MIT"
requires-python = ">=3.11"
dependencies = []
""",
        encoding="utf-8",
    )
    (pbt_dir / "README.md").write_text("# tear-pbt\n\nProperty testing.\n", encoding="utf-8")
    (pbt_dir / "src" / "tear_pbt" / "__init__.py").write_text(
        '__all__ = ["MARKER"]\nMARKER = "tear-pbt-ok"\n', encoding="utf-8"
    )
    (pbt_dir / "src" / "tear_pbt" / "py.typed").write_text("", encoding="utf-8")
    (pbt_dir / "src" / "tear_pbt" / "_core" / "__init__.py").write_text("", encoding="utf-8")
    # Stray files that MUST NOT leak into wheels:
    (pbt_dir / "src" / "tear_pbt" / "_core" / "libtear_pbt_ffi.dylib").write_bytes(b"STRAY_MAC_DYLIB")
    (pbt_dir / "src" / "tear_pbt" / "_core" / "libtear_pbt_ffi.so").write_bytes(b"STRAY_LINUX_SO")
    (pbt_dir / "src" / "tear_pbt" / "_core" / "tear_pbt_ffi.dll").write_bytes(b"STRAY_WIN_DLL")
    (pbt_dir / "src" / "tear_pbt" / ".DS_Store").write_bytes(b"JUNK")
    pycache = pbt_dir / "src" / "tear_pbt" / "__pycache__"
    pycache.mkdir()
    (pycache / "__init__.cpython-312.pyc").write_bytes(b"PYC_JUNK")
    stray_tests = pbt_dir / "src" / "tear_pbt" / "tests"
    stray_tests.mkdir()
    (stray_tests / "test_ignore.py").write_text("assert False\n", encoding="utf-8")

    # hosts/python/ (tear-host)
    host_dir = root / "hosts" / "python"
    (host_dir / "src" / "tear_host").mkdir(parents=True, exist_ok=True)
    (host_dir / "pyproject.toml").write_text(
        f"""\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "tear-host"
version = "{version}"
description = "Python host helper for tear host protocol v4"
license = "MIT"
requires-python = ">=3.11"
dependencies = []
""",
        encoding="utf-8",
    )
    (host_dir / "src" / "tear_host" / "__init__.py").write_text(
        'PROTOCOL_VERSION = 4\n', encoding="utf-8"
    )
    (host_dir / "src" / "tear_host" / "py.typed").write_text("", encoding="utf-8")

    return root


def _make_fake_tear_script(path: Path, version: str = "0.4.0") -> Path:
    path.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "tear {version}"; exit 0; fi\necho "args:$*"\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _host_platform_tag() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "macosx_11_0_arm64"
    if sys.platform.startswith("linux") and platform.machine() in ("x86_64", "amd64"):
        return "manylinux_2_17_x86_64"
    return "any"


# ---------------------------------------------------------------------------
# PEP 427 wheel construction & verification tests
# ---------------------------------------------------------------------------


def test_build_all_four_wheels_pep427_invariants_and_reproducibility(tmp_path: Path) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear")
    pbt_so = tmp_path / "libtear_pbt_ffi.so"
    pbt_so.write_bytes(b"\x7fELF_FAKE_LINUX_SO_PAYLOAD")
    pbt_dylib = tmp_path / "libtear_pbt_ffi.dylib"
    pbt_dylib.write_bytes(b"\xcf\xfa\xed\xfe_FAKE_MAC_DYLIB_PAYLOAD")

    out_linux = tmp_path / "dist-linux"
    w_meta = wb.build_meta_wheel(repo, out_linux)
    w_host = wb.build_host_wheel(repo, out_linux)
    w_pbt_linux = wb.build_pbt_wheel(
        repo, out_linux, platform_tag="manylinux_2_35_x86_64", native_lib_path=pbt_so
    )
    w_cli_linux = wb.build_cli_wheel(
        repo, out_linux, platform_tag="manylinux_2_35_x86_64", tear_bin_path=tear_bin
    )

    assert w_meta.name == "tear-0.4.0-py3-none-any.whl"
    assert w_host.name == "tear_host-0.4.0-py3-none-any.whl"
    assert w_pbt_linux.name == "tear_pbt-0.4.0-py3-none-manylinux_2_35_x86_64.whl"
    assert w_cli_linux.name == "tear_cli-0.4.0-py3-none-manylinux_2_35_x86_64.whl"

    for whl in (w_meta, w_host, w_pbt_linux, w_cli_linux):
        assert wb.verify_wheel(whl) == []

    # Check Linux tear-pbt wheel excludes foreign .dylib/.dll, __pycache__, .pyc, .DS_Store, tests/
    with zipfile.ZipFile(w_pbt_linux) as zf:
        names = set(zf.namelist())
        assert "tear_pbt/_core/libtear_pbt_ffi.so" in names
        assert zf.read("tear_pbt/_core/libtear_pbt_ffi.so") == b"\x7fELF_FAKE_LINUX_SO_PAYLOAD"
        assert "tear_pbt/_core/libtear_pbt_ffi.dylib" not in names
        assert "tear_pbt/_core/tear_pbt_ffi.dll" not in names
        assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
        assert not any(".DS_Store" in n for n in names)
        assert not any("/tests/" in n or n.startswith("tear_pbt/tests/") for n in names)
        assert "tear_pbt-0.4.0.dist-info/licenses/LICENSE" in names

        so_info = zf.getinfo("tear_pbt/_core/libtear_pbt_ffi.so")
        assert (so_info.external_attr >> 16) & 0o777 == 0o755
        py_info = zf.getinfo("tear_pbt/__init__.py")
        assert (py_info.external_attr >> 16) & 0o777 == 0o644

        wheel_text = zf.read("tear_pbt-0.4.0.dist-info/WHEEL").decode()
        assert "Root-Is-Purelib: false\n" in wheel_text
        assert "Tag: py3-none-manylinux_2_35_x86_64\n" in wheel_text

        meta_text = zf.read("tear_pbt-0.4.0.dist-info/METADATA").decode()
        assert "Metadata-Version: 2.1\n" in meta_text
        assert "Name: tear-pbt\n" in meta_text
        assert "Version: 0.4.0\n" in meta_text
        assert "Description-Content-Type: text/markdown\n" in meta_text
        assert "# tear-pbt\n" in meta_text

        # Manually recompute every RECORD SHA-256 digest and byte size independently
        rec_rows = list(csv.reader(io.StringIO(zf.read("tear_pbt-0.4.0.dist-info/RECORD").decode())))
        assert rec_rows[-1] == ["tear_pbt-0.4.0.dist-info/RECORD", "", ""]
        for path, digest, size_str in rec_rows[:-1]:
            raw = zf.read(path)
            expected = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
            assert digest == expected
            assert size_str == str(len(raw))

    # Check macOS tear-pbt wheel excludes Linux .so
    out_mac = tmp_path / "dist-mac"
    w_pbt_mac = wb.build_pbt_wheel(
        repo, out_mac, platform_tag="macosx_11_0_arm64", native_lib_path=pbt_dylib
    )
    assert wb.verify_wheel(w_pbt_mac) == []
    with zipfile.ZipFile(w_pbt_mac) as zf:
        names = set(zf.namelist())
        assert "tear_pbt/_core/libtear_pbt_ffi.dylib" in names
        assert zf.read("tear_pbt/_core/libtear_pbt_ffi.dylib") == b"\xcf\xfa\xed\xfe_FAKE_MAC_DYLIB_PAYLOAD"
        assert "tear_pbt/_core/libtear_pbt_ffi.so" not in names

    # Check tear-cli wheel layout and executable permissions
    with zipfile.ZipFile(w_cli_linux) as zf:
        names = set(zf.namelist())
        assert "tear_cli-0.4.0.data/scripts/tear" in names
        assert "tear_cli/__init__.py" in names
        assert "tear_cli/__main__.py" in names
        assert "tear_cli/py.typed" in names
        bin_info = zf.getinfo("tear_cli-0.4.0.data/scripts/tear")
        assert (bin_info.external_attr >> 16) & 0o777 == 0o755

    # Check tear meta-package wheel metadata and exact version pins
    with zipfile.ZipFile(w_meta) as zf:
        wheel_text = zf.read("tear-0.4.0.dist-info/WHEEL").decode()
        assert "Root-Is-Purelib: true\n" in wheel_text
        meta_text = zf.read("tear-0.4.0.dist-info/METADATA").decode()
        assert "Requires-Dist: tear-pbt==0.4.0\n" in meta_text
        assert "Requires-Dist: tear-host==0.4.0\n" in meta_text
        assert "Requires-Dist: tear-cli==0.4.0\n" in meta_text

    # Reproducibility: rebuilding in another directory yields byte-for-byte identical wheels
    out_repeat = tmp_path / "dist-repeat"
    w_pbt_repeat = wb.build_pbt_wheel(
        repo, out_repeat, platform_tag="manylinux_2_35_x86_64", native_lib_path=pbt_so
    )
    assert w_pbt_repeat.read_bytes() == w_pbt_linux.read_bytes()


def test_verify_wheel_catches_planted_record_and_permission_bugs(tmp_path: Path) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear")
    whl = wb.build_cli_wheel(repo, tmp_path / "dist", platform_tag="macosx_11_0_arm64", tear_bin_path=tear_bin)
    assert wb.verify_wheel(whl) == []

    # Planted bug 1: tamper with a file without updating RECORD
    tampered_record = tmp_path / "tampered-record.whl"
    with zipfile.ZipFile(whl, "r") as zin, zipfile.ZipFile(tampered_record, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "tear_cli/py.typed":
                data = b"tampered"
            zout.writestr(info, data)
    # Rename to matching wheel filename so filename check doesn't mask RECORD error
    tampered_named = tmp_path / "bad1" / whl.name
    tampered_named.parent.mkdir()
    tampered_record.replace(tampered_named)
    errs = wb.verify_wheel(tampered_named)
    assert any("RECORD hash mismatch" in e for e in errs)
    assert any("RECORD size mismatch" in e for e in errs)

    # Planted bug 2: strip executable mode bits from .data/scripts/tear
    bad_mode_whl = tmp_path / "bad2" / whl.name
    bad_mode_whl.parent.mkdir()
    with zipfile.ZipFile(whl, "r") as zin, zipfile.ZipFile(bad_mode_whl, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            new_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            new_info.external_attr = (
                wb.MODE_FILE if info.filename.endswith("/scripts/tear") else info.external_attr
            )
            zout.writestr(new_info, data)
    errs = wb.verify_wheel(bad_mode_whl)
    assert any("executable permissions" in e for e in errs)


# ---------------------------------------------------------------------------
# Real venv installation & tear_cli.binary_path() tests
# ---------------------------------------------------------------------------


def test_tear_cli_wheel_installs_into_venv_and_runs(tmp_path: Path) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear", version="0.4.0")
    pbt_lib = tmp_path / ("libtear_pbt_ffi.dylib" if sys.platform == "darwin" else "libtear_pbt_ffi.so")
    pbt_lib.write_bytes(b"SYNTHETIC_LIB")

    tag = _host_platform_tag()
    wheelhouse = tmp_path / "wheelhouse"
    wb.build_meta_wheel(repo, wheelhouse)
    wb.build_host_wheel(repo, wheelhouse)
    wb.build_pbt_wheel(repo, wheelhouse, platform_tag=tag, native_lib_path=pbt_lib)
    wb.build_cli_wheel(repo, wheelhouse, platform_tag=tag, tear_bin_path=tear_bin)

    # Create a real virtualenv and install `tear` from the local wheelhouse via pip.
    venv_dir = tmp_path / "venv"
    venv.create(venv_dir, with_pip=True)
    bin_dir = venv_dir / ("Scripts" if sys.platform == "win32" else "bin")
    venv_python = bin_dir / ("python.exe" if sys.platform == "win32" else "python")
    venv_tear = bin_dir / ("tear.exe" if sys.platform == "win32" else "tear")

    pip_check = subprocess.run(
        [str(venv_python), "-m", "pip", "--version"], capture_output=True, text=True, check=False
    )
    if pip_check.returncode != 0:
        pytest.skip(f"pip not available in venv: {pip_check.stderr}")

    install = subprocess.run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            "tear",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert install.returncode == 0, f"pip install failed:\n{install.stdout}\n{install.stderr}"
    assert venv_tear.is_file()
    assert bool(venv_tear.stat().st_mode & stat.S_IXUSR)

    # Direct native invocation from venv/bin/tear
    direct = subprocess.run([str(venv_tear), "--version"], capture_output=True, text=True, check=True)
    assert direct.stdout.strip() == "tear 0.4.0"

    # Strip PATH so discovery must use venv's scripts dir, not PATH
    clean_env = {"PATH": "/usr/bin:/bin"}
    resolved = subprocess.run(
        [str(venv_python), "-c", "import tear_cli; print(tear_cli.binary_path())"],
        capture_output=True,
        text=True,
        env=clean_env,
        check=True,
    )
    assert Path(resolved.stdout.strip()).resolve() == venv_tear.resolve()

    # `python -m tear_cli` forwards cleanly
    mod_run = subprocess.run(
        [str(venv_python), "-m", "tear_cli", "--version"],
        capture_output=True,
        text=True,
        env=clean_env,
        check=True,
    )
    assert mod_run.stdout.strip() == "tear 0.4.0"

    # All companion packages installed in lockstep
    imports = subprocess.run(
        [
            str(venv_python),
            "-c",
            "import tear_pbt, tear_host, tear_cli; assert tear_pbt.MARKER == 'tear-pbt-ok'; assert tear_host.PROTOCOL_VERSION == 4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert imports.returncode == 0


def test_tear_cli_binary_path_resolution_and_missing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_tear_script(tmp_path / "tear")
    monkeypatch.setenv("TEAR_BIN", str(fake_bin))
    assert tear_cli.binary_path() == fake_bin
    assert tear_cli.main(["--version"], exec_process=False) == 0

    # Planted bug: TEAR_BIN pointing to non-existent file fails immediately
    monkeypatch.setenv("TEAR_BIN", str(tmp_path / "does-not-exist"))
    with pytest.raises(FileNotFoundError, match="TEAR_BIN"):
        tear_cli.binary_path()

    # No TEAR_BIN, no scripts dir hit, empty PATH -> clear FileNotFoundError
    monkeypatch.delenv("TEAR_BIN", raising=False)
    monkeypatch.setattr(tear_cli, "_candidate_script_dirs", lambda: [tmp_path / "empty-bin"])
    monkeypatch.setattr(tear_cli.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="could not find"):
        tear_cli.binary_path()


# ---------------------------------------------------------------------------
# Linux ELF parsing & manylinux tag tests
# ---------------------------------------------------------------------------


def test_linux_elf_glibc_version_and_manylinux_tags() -> None:
    v_2004 = linux_builder.parse_elf_glibc_version(READELF_VERSION_UBUNTU_2004)
    v_2204 = linux_builder.parse_elf_glibc_version(READELF_VERSION_UBUNTU_2204)
    v_2404 = linux_builder.parse_elf_glibc_version(READELF_VERSION_UBUNTU_2404)
    v_old = linux_builder.parse_elf_glibc_version(READELF_VERSION_OLD_GLIBC)

    assert v_2004 == (2, 31)
    assert v_2204 == (2, 35)
    assert v_2404 == (2, 39)
    assert v_old == (2, 14)

    assert linux_builder.compute_manylinux_tag([v_2004]) == ("manylinux_2_31_x86_64", (2, 31))
    assert linux_builder.compute_manylinux_tag([v_2204]) == ("manylinux_2_35_x86_64", (2, 35))
    assert linux_builder.compute_manylinux_tag([v_2404]) == ("manylinux_2_39_x86_64", (2, 39))
    # Floor at manylinux_2_17_x86_64
    assert linux_builder.compute_manylinux_tag([v_old]) == ("manylinux_2_17_x86_64", (2, 17))
    assert linux_builder.compute_manylinux_tag([None, None]) == ("manylinux_2_17_x86_64", (2, 17))
    # Highest across both tear and libtear_pbt_ffi.so wins
    assert linux_builder.compute_manylinux_tag([(2, 31), (2, 35)]) == (
        "manylinux_2_35_x86_64",
        (2, 35),
    )

    assert "Ubuntu 20.04+" in linux_builder.describe_ubuntu_compat((2, 31))
    assert "Ubuntu 22.04+" in linux_builder.describe_ubuntu_compat((2, 35))
    assert "Ubuntu 24.04+" in linux_builder.describe_ubuntu_compat((2, 39))


def test_linux_elf_deps_and_arch_catch_planted_bugs(tmp_path: Path) -> None:
    fake = tmp_path / "tear"
    fake.write_bytes(b"ELF")

    # Good x86-64 + allowed libs pass
    assert "X86-64" in linux_builder.verify_elf_x86_64(fake, readelf_output=READELF_HEADER_X86_64)
    needed = linux_builder.verify_manylinux_deps(fake, readelf_output=READELF_DYNAMIC_ALLOWED)
    assert needed == ["libgcc_s.so.1", "libm.so.6", "libc.so.6", "ld-linux-x86-64.so.2"]

    # Planted bug: wrong architecture (AArch64) rejected
    with pytest.raises(RuntimeError, match="expected x86-64"):
        linux_builder.verify_elf_x86_64(fake, readelf_output=READELF_HEADER_AARCH64)

    # Planted bug: disallowed shared libraries (libssl.so.3, libstdc++.so.6) rejected
    with pytest.raises(RuntimeError, match="libssl\\.so\\.3"):
        linux_builder.verify_manylinux_deps(fake, readelf_output=READELF_DYNAMIC_DISALLOWED)


# ---------------------------------------------------------------------------
# macOS verification & binary --version check tests
# ---------------------------------------------------------------------------


def test_macos_arch_and_otool_catch_planted_bugs(tmp_path: Path) -> None:
    dylib = tmp_path / "libtear_pbt_ffi.dylib"
    dylib.write_bytes(b"MACHO")

    assert macos_builder.verify_macos_arm64_arch(dylib, lipo_output="arm64\n") == ["arm64"]
    assert macos_builder.verify_macos_arm64_arch(dylib, lipo_output="arm64 arm64e\n") == [
        "arm64",
        "arm64e",
    ]
    libs = macos_builder.verify_macos_system_libs(dylib, otool_output=OTOOL_VALID_DYLIB)
    assert "/usr/lib/libSystem.B.dylib" in libs

    # Planted bug: x86_64-only binary rejected
    with pytest.raises(RuntimeError, match="expected 'arm64'"):
        macos_builder.verify_macos_arm64_arch(dylib, lipo_output="x86_64\n")

    # Planted bug: Homebrew dynamic library leak rejected
    tear_bin = tmp_path / "tear"
    tear_bin.write_bytes(b"MACHO")
    with pytest.raises(RuntimeError, match="/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib"):
        macos_builder.verify_macos_system_libs(tear_bin, otool_output=OTOOL_HOMEBREW_LEAK)


def test_verify_tear_binary_version_catches_mismatch(tmp_path: Path) -> None:
    good = _make_fake_tear_script(tmp_path / "tear-good", version="0.4.0")
    wb.verify_tear_binary_version(good, "0.4.0")

    # Planted bug: mismatched version
    wrong = _make_fake_tear_script(tmp_path / "tear-wrong", version="0.3.9")
    with pytest.raises(RuntimeError, match="reports version '0.3.9', expected '0.4.0'"):
        wb.verify_tear_binary_version(wrong, "0.4.0")

    # Planted bug: garbage stdout
    garbage = tmp_path / "tear-bad-out"
    garbage.write_text("#!/bin/sh\necho 'not-a-version'\n", encoding="utf-8")
    garbage.chmod(0o755)
    with pytest.raises(RuntimeError, match="unexpected"):
        wb.verify_tear_binary_version(garbage, "0.4.0")


# ---------------------------------------------------------------------------
# Platform driver scripts (synthetic end-to-end without cargo)
# ---------------------------------------------------------------------------


def test_macos_and_linux_build_scripts_end_to_end_with_synthetic_binaries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear")
    pbt_dylib = tmp_path / "libtear_pbt_ffi.dylib"
    pbt_dylib.write_bytes(b"FAKE_DYLIB")
    pbt_so = tmp_path / "libtear_pbt_ffi.so"
    pbt_so.write_bytes(b"FAKE_SO")

    mac_out = tmp_path / "dist-mac"
    rc_mac = macos_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(mac_out),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(pbt_dylib),
            "--skip-build",
            "--skip-binary-checks",
        ]
    )
    assert rc_mac == 0
    mac_stdout = capsys.readouterr().out
    assert "macosx_11_0_arm64" in mac_stdout
    assert sorted(p.name for p in mac_out.glob("*.whl")) == [
        "tear-0.4.0-py3-none-any.whl",
        "tear_cli-0.4.0-py3-none-macosx_11_0_arm64.whl",
        "tear_host-0.4.0-py3-none-any.whl",
        "tear_pbt-0.4.0-py3-none-macosx_11_0_arm64.whl",
    ]

    linux_out = tmp_path / "dist-linux"
    rc_linux = linux_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(linux_out),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(pbt_so),
            "--platform-tag",
            "manylinux_2_35_x86_64",
            "--skip-build",
            "--skip-binary-checks",
        ]
    )
    assert rc_linux == 0
    linux_stdout = capsys.readouterr().out
    assert "manylinux_2_35_x86_64" in linux_stdout
    assert "Ubuntu 22.04+" in linux_stdout
    assert sorted(p.name for p in linux_out.glob("*.whl")) == [
        "tear-0.4.0-py3-none-any.whl",
        "tear_cli-0.4.0-py3-none-manylinux_2_35_x86_64.whl",
        "tear_host-0.4.0-py3-none-any.whl",
        "tear_pbt-0.4.0-py3-none-manylinux_2_35_x86_64.whl",
    ]


# ---------------------------------------------------------------------------
# Consistency --check tests (including planted version drift & committed .whl)
# ---------------------------------------------------------------------------


def test_consistency_check_passes_on_real_repo() -> None:
    assert wb.check_consistency(REPO_ROOT) == []
    assert wb.main(["--check", "--repo-root", str(REPO_ROOT)]) == 0


def test_consistency_check_catches_planted_version_mismatch_and_committed_wheel(
    tmp_path: Path,
) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    assert wb.check_consistency(repo) == []

    # Planted bug 1: drift pbt/python/pyproject.toml version
    pbt_toml = repo / "pbt" / "python" / "pyproject.toml"
    original_pbt = pbt_toml.read_text(encoding="utf-8")
    pbt_toml.write_text(original_pbt.replace('version = "0.4.0"', 'version = "0.1.0"'), encoding="utf-8")
    errs = wb.check_consistency(repo)
    assert any("version mismatch" in e and "pbt/python/pyproject.toml" in e for e in errs)
    assert wb.main(["--check", "--repo-root", str(repo)]) == 1
    pbt_toml.write_text(original_pbt, encoding="utf-8")

    # Planted bug 2: drift meta-package dependency pin
    meta_toml = repo / "python" / "pyproject.toml"
    original_meta = meta_toml.read_text(encoding="utf-8")
    meta_toml.write_text(
        original_meta.replace("tear-cli==0.4.0", "tear-cli==0.3.0"), encoding="utf-8"
    )
    errs = wb.check_consistency(repo)
    assert any("expected dependencies" in e for e in errs)
    meta_toml.write_text(original_meta, encoding="utf-8")

    # Planted bug 3: committed .whl file in git
    if shutil.which("git") is not None:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        stray_whl = repo / "stray-0.4.0-py3-none-any.whl"
        stray_whl.write_bytes(b"PK")
        subprocess.run(["git", "add", stray_whl.name], cwd=repo, check=True)
        errs = wb.check_consistency(repo)
        assert any("built wheel must not be committed in git" in e for e in errs)
