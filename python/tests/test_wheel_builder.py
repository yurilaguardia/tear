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
import site
import stat
import subprocess
import sys
import sysconfig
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


# ---------------------------------------------------------------------------
# Regression tests for packaging, CLI lookup, platform checks, and git checks
# ---------------------------------------------------------------------------


def _compile_test_shared_lib(src_dir: Path, name: str, c_source: str) -> Path:
    c_file = src_dir / f"{name}.c"
    c_file.write_text(c_source, encoding="utf-8")
    if sys.platform == "darwin":
        out = src_dir / f"{name}.dylib"
        compiler = shutil.which("clang") or shutil.which("cc")
        if compiler is None:
            pytest.skip("no C compiler available to build test shared library")
        cmd = [compiler, "-dynamiclib", "-o", str(out), str(c_file)]
    else:
        out = src_dir / f"{name}.so"
        compiler = shutil.which("cc") or shutil.which("clang")
        if compiler is None:
            pytest.skip("no C compiler available to build test shared library")
        cmd = [compiler, "-shared", "-fPIC", "-o", str(out), str(c_file)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def test_egg_info_and_stray_dist_info_excluded_and_rejected_by_verify_wheel(
    tmp_path: Path,
) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    host_src = repo / "hosts" / "python" / "src"

    # Simulate leftover setuptools metadata & cache dirs inside src/
    egg_info = host_src / "tear_host.egg-info"
    egg_info.mkdir()
    (egg_info / "PKG-INFO").write_text("Name: tear-host\n", encoding="utf-8")
    (egg_info / "top_level.txt").write_text("tear_host\n", encoding="utf-8")

    stray_dist_info = host_src / "foreign_pkg-0.1.0.dist-info"
    stray_dist_info.mkdir()
    (stray_dist_info / "METADATA").write_text("Name: foreign\n", encoding="utf-8")

    for cache_dir in (".mypy_cache", ".ruff_cache", ".pytest_cache"):
        d = host_src / "tear_host" / cache_dir
        d.mkdir()
        (d / "cached.json").write_text("{}", encoding="utf-8")

    out_dir = tmp_path / "dist"
    whl = wb.build_host_wheel(repo, out_dir)
    assert wb.verify_wheel(whl) == []

    with zipfile.ZipFile(whl) as zf:
        names = zf.namelist()
        assert not any(".egg-info" in n for n in names)
        assert not any("foreign_pkg-0.1.0.dist-info" in n for n in names)
        assert not any(c in n for n in names for c in (".mypy_cache", ".ruff_cache", ".pytest_cache"))

    # Planted bug 1: wheel containing a stray .egg-info/ entry (even with valid RECORD)
    meta = wb.metadata_from_pyproject(repo / "hosts" / "python" / "pyproject.toml")
    egg_whl = wb.build_wheel(
        out_dir=tmp_path / "bad-egg",
        metadata=meta,
        tag="py3-none-any",
        root_is_purelib=True,
        entries=[
            wb.WheelEntry("tear_host/__init__.py", b"PROTOCOL_VERSION = 4\n"),
            wb.WheelEntry("tear_host.egg-info/PKG-INFO", b"Name: tear-host\n"),
        ],
    )
    egg_errs = wb.verify_wheel(egg_whl)
    assert any(".egg-info" in e for e in egg_errs)

    # Planted bug 2: wheel containing a nested foreign .dist-info/ entry (even with valid RECORD)
    nested_dist_whl = wb.build_wheel(
        out_dir=tmp_path / "bad-nested-dist",
        metadata=meta,
        tag="py3-none-any",
        root_is_purelib=True,
        entries=[
            wb.WheelEntry("tear_host/__init__.py", b"PROTOCOL_VERSION = 4\n"),
            wb.WheelEntry("tear_host/foreign-0.1.0.dist-info/METADATA", b"Name: foreign\n"),
        ],
    )
    nested_errs = wb.verify_wheel(nested_dist_whl)
    assert any(".dist-info" in e for e in nested_errs)


def test_tear_cli_user_install_prefers_user_scripts_over_system_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys_prefix = tmp_path / "usr" / "local"
    sys_scripts = sys_prefix / "bin"
    sys_site = sys_prefix / "lib" / "python3.13" / "site-packages"
    sys_scripts.mkdir(parents=True)
    sys_site.mkdir(parents=True)
    sys_tear = _make_fake_tear_script(sys_scripts / "tear", version="0.3.1")

    user_base = tmp_path / "home" / ".local"
    user_scripts = user_base / "bin"
    user_site = user_base / "lib" / "python3.13" / "site-packages"
    user_scripts.mkdir(parents=True)
    user_site.mkdir(parents=True)
    user_tear = _make_fake_tear_script(user_scripts / "tear", version="0.4.0")

    user_pkg_init = user_site / "tear_cli" / "__init__.py"
    user_pkg_init.parent.mkdir(parents=True)
    user_pkg_init.write_text("# fake user install\n", encoding="utf-8")

    sys_pkg_init = sys_site / "tear_cli" / "__init__.py"
    sys_pkg_init.parent.mkdir(parents=True)
    sys_pkg_init.write_text("# fake system install\n", encoding="utf-8")

    def fake_get_path(name: str, scheme: str | None = None, *_args: object, **_kwargs: object) -> str:
        if scheme is not None and "user" in scheme:
            if name == "scripts":
                return str(user_scripts)
            if name in ("purelib", "platlib"):
                return str(user_site)
        else:
            if name == "scripts":
                return str(sys_scripts)
            if name in ("purelib", "platlib"):
                return str(sys_site)
        raise KeyError(name)

    monkeypatch.delenv("TEAR_BIN", raising=False)
    monkeypatch.setattr(sysconfig, "get_path", fake_get_path)
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    monkeypatch.setattr(sys, "executable", str(sys_scripts / "python3"))
    monkeypatch.setattr(sys, "prefix", str(sys_prefix))

    # Case 1: tear_cli was imported from user site-packages -> MUST pick user scripts (0.4.0)
    monkeypatch.setattr(tear_cli, "__file__", str(user_pkg_init))
    resolved_user = tear_cli.binary_path()
    assert resolved_user.resolve() == user_tear.resolve()

    # Case 2: tear_cli was imported from system site-packages -> prefers system scripts (0.3.1)
    monkeypatch.setattr(tear_cli, "__file__", str(sys_pkg_init))
    resolved_sys = tear_cli.binary_path()
    assert resolved_sys.resolve() == sys_tear.resolve()


def test_tear_cli_source_install_refuses_to_emit_binaryless_wheel(tmp_path: Path) -> None:
    pip_python = sys.executable
    pip_check = subprocess.run(
        [pip_python, "-m", "pip", "--version"], capture_output=True, text=True, check=False
    )
    if pip_check.returncode != 0:
        venv_dir = tmp_path / "pip-venv"
        venv.create(venv_dir, with_pip=True)
        bin_dir = venv_dir / ("Scripts" if sys.platform == "win32" else "bin")
        pip_python = str(bin_dir / ("python.exe" if sys.platform == "win32" else "python"))

    wheel_out = tmp_path / "pip-wheel-out"
    wheel_out.mkdir()
    proc = subprocess.run(
        [
            pip_python,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_out),
            str(REPO_ROOT / "python" / "cli"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, f"expected source build to fail, but it succeeded:\n{combined}"
    assert list(wheel_out.glob("*.whl")) == []
    assert "build_macos_arm64.py" in combined
    assert "build_linux_x86_64.py" in combined

    # Official wheel builder still builds tear-cli cleanly and excludes _pep517.py
    tear_bin = _make_fake_tear_script(tmp_path / "tear", version=wb.read_cargo_version(REPO_ROOT))
    whl = wb.build_cli_wheel(
        REPO_ROOT, tmp_path / "official-out", platform_tag="macosx_11_0_arm64", tear_bin_path=tear_bin
    )
    assert wb.verify_wheel(whl) == []
    with zipfile.ZipFile(whl) as zf:
        assert not any("_pep517" in name for name in zf.namelist())


def test_linux_platform_tag_override_rejects_lower_glibc_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear")
    pbt_so = tmp_path / "libtear_pbt_ffi.so"
    pbt_so.write_bytes(b"FAKE_SO")

    monkeypatch.setattr(linux_builder, "preflight_linux_tools", lambda **_kw: None)
    monkeypatch.setattr(linux_builder, "verify_elf_x86_64", lambda _p: "X86-64")
    monkeypatch.setattr(linux_builder, "verify_manylinux_deps", lambda _p: ["libc.so.6"])
    monkeypatch.setattr(linux_builder, "verify_tear_binary_version", lambda _p, _v: None)
    monkeypatch.setattr(
        linux_builder,
        "detect_elf_glibc_version",
        lambda p: (2, 39) if p.name == "tear" else (2, 34),
    )
    monkeypatch.setattr(sys, "platform", "darwin")  # skip live Linux dlopen in this tag test

    # Lower --platform-tag than detected (2, 39) MUST fail and emit no wheels
    out_bad = tmp_path / "dist-bad"
    rc_bad = linux_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(out_bad),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(pbt_so),
            "--platform-tag",
            "manylinux_2_35_x86_64",
            "--skip-build",
        ]
    )
    err_out = capsys.readouterr().err
    assert rc_bad == 1
    assert "manylinux_2_35_x86_64" in err_out
    assert "manylinux_2_39_x86_64" in err_out
    assert not out_bad.exists() or list(out_bad.glob("*.whl")) == []

    # Higher --platform-tag override is accepted
    out_ok = tmp_path / "dist-ok"
    rc_ok = linux_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(out_ok),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(pbt_so),
            "--platform-tag",
            "manylinux_2_40_x86_64",
            "--skip-build",
        ]
    )
    assert rc_ok == 0
    assert (out_ok / "tear_cli-0.4.0-py3-none-manylinux_2_40_x86_64.whl").is_file()


def test_verify_pbt_lib_abi_rejects_stale_and_accepts_v2_in_builders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lib_v1 = _compile_test_shared_lib(
        tmp_path,
        "libtear_pbt_v1",
        "#include <stdint.h>\nuint32_t tear_pbt_abi_version(void) { return 1; }\n",
    )
    lib_v2 = _compile_test_shared_lib(
        tmp_path,
        "libtear_pbt_v2",
        "#include <stdint.h>\nuint32_t tear_pbt_abi_version(void) { return 2; }\n",
    )
    lib_missing = _compile_test_shared_lib(
        tmp_path,
        "libtear_pbt_missing",
        "int other_symbol(void) { return 0; }\n",
    )

    assert wb.verify_pbt_lib_abi(lib_v2) == 2
    with pytest.raises(RuntimeError, match="ABI 1.*expected 2"):
        wb.verify_pbt_lib_abi(lib_v1)
    with pytest.raises(RuntimeError, match="tear_pbt_abi_version"):
        wb.verify_pbt_lib_abi(lib_missing)

    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear")

    # Verify macOS builder calls verify_pbt_lib_abi when running on macOS arm64
    monkeypatch.setattr(macos_builder, "preflight_macos_tools", lambda **_kw: None)
    monkeypatch.setattr(macos_builder, "verify_macos_arm64_arch", lambda _p: ["arm64"])
    monkeypatch.setattr(macos_builder, "verify_macos_system_libs", lambda _p: ["/usr/lib/libSystem.B.dylib"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")

    rc_mac_v1 = macos_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(tmp_path / "mac-v1"),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(lib_v1),
            "--skip-build",
        ]
    )
    assert rc_mac_v1 == 1
    assert "ABI 1" in capsys.readouterr().err

    rc_mac_v2 = macos_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(tmp_path / "mac-v2"),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(lib_v2),
            "--skip-build",
        ]
    )
    assert rc_mac_v2 == 0
    capsys.readouterr()

    # Verify Linux builder calls verify_pbt_lib_abi when running on Linux x86_64
    monkeypatch.setattr(linux_builder, "preflight_linux_tools", lambda **_kw: None)
    monkeypatch.setattr(linux_builder, "verify_elf_x86_64", lambda _p: "X86-64")
    monkeypatch.setattr(linux_builder, "verify_manylinux_deps", lambda _p: ["libc.so.6"])
    monkeypatch.setattr(linux_builder, "detect_elf_glibc_version", lambda _p: (2, 34))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    rc_lin_v1 = linux_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(tmp_path / "lin-v1"),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(lib_v1),
            "--skip-build",
        ]
    )
    assert rc_lin_v1 == 1
    assert "ABI 1" in capsys.readouterr().err

    rc_lin_v2 = linux_builder.main(
        [
            "--repo-root",
            str(repo),
            "--out-dir",
            str(tmp_path / "lin-v2"),
            "--tear-bin",
            str(tear_bin),
            "--pbt-lib",
            str(lib_v2),
            "--skip-build",
        ]
    )
    assert rc_lin_v2 == 0


def test_tear_cli_relative_tear_bin_override_works_for_main_and_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "cwd"
    path_dir = tmp_path / "path-bin"
    cwd_dir.mkdir()
    path_dir.mkdir()

    local_tear = _make_fake_tear_script(cwd_dir / "tear", version="0.3.1")
    _make_fake_tear_script(path_dir / "tear", version="0.4.0")

    env_with_path = {
        "PATH": f"{path_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "TEAR_BIN": "./tear",
        "PYTHONPATH": str(CLI_SRC_DIR),
    }

    # Both `python -m tear_cli` and `tear_cli.main()` MUST execute ./tear (0.3.1), NOT PATH (0.4.0)
    mod_proc = subprocess.run(
        [sys.executable, "-m", "tear_cli", "--version"],
        cwd=cwd_dir,
        env=env_with_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert mod_proc.stdout.strip() == "tear 0.3.1"

    main_proc = subprocess.run(
        [sys.executable, "-c", "import tear_cli; raise SystemExit(tear_cli.main(['--version']))"],
        cwd=cwd_dir,
        env=env_with_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert main_proc.stdout.strip() == "tear 0.3.1"

    # With no `tear` on PATH at all, TEAR_BIN=./tear must still succeed via tear_cli.main()
    env_no_tear_on_path = {
        "PATH": "/usr/bin:/bin",
        "TEAR_BIN": "./tear",
        "PYTHONPATH": str(CLI_SRC_DIR),
    }
    main_no_path = subprocess.run(
        [sys.executable, "-c", "import tear_cli; raise SystemExit(tear_cli.main(['--version']))"],
        cwd=cwd_dir,
        env=env_no_tear_on_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert main_no_path.stdout.strip() == "tear 0.3.1"

    # binary_path() returns an absolute path for TEAR_BIN=./tear and resolves bare names via PATH
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("TEAR_BIN", "./tear")
    bp = tear_cli.binary_path()
    assert bp.is_absolute()
    assert bp.resolve() == local_tear.resolve()

    custom_path_bin = _make_fake_tear_script(path_dir / "custom-tear-bin", version="0.4.0")
    monkeypatch.setenv("PATH", f"{path_dir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    monkeypatch.setenv("TEAR_BIN", "custom-tear-bin")
    bp_bare = tear_cli.binary_path()
    assert bp_bare.is_absolute()
    assert bp_bare.resolve() == custom_path_bin.resolve()


def test_consistency_check_reports_git_errors_and_missing_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Non-git directory succeeds cleanly
    plain_repo = _make_synthetic_repo(tmp_path / "plain-repo")
    assert wb.check_consistency(plain_repo) == []

    # Corrupt/truncated git index MUST fail --check instead of returning success
    git_repo = _make_synthetic_repo(tmp_path / "git-repo")
    if shutil.which("git") is not None:
        subprocess.run(["git", "init", "-q"], cwd=git_repo, check=True)
        (git_repo / ".git" / "index").write_bytes(b"DIRC")  # truncated index -> git exit 128
        errs = wb.check_consistency(git_repo)
        assert any("git ls-files" in e and "128" in e for e in errs), f"unexpected errors: {errs}"
        assert wb.main(["--check", "--repo-root", str(git_repo)]) == 1

    # Missing git executable when .git exists MUST report an error instead of crashing
    no_git_repo = _make_synthetic_repo(tmp_path / "no-git-repo")
    (no_git_repo / ".git").mkdir()

    def _raise_missing_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError(2, "No such file or directory", "git")

    monkeypatch.setattr(wb.subprocess, "run", _raise_missing_git)
    errs = wb.check_consistency(no_git_repo)
    assert any("git" in e.lower() for e in errs), f"unexpected errors: {errs}"
    assert wb.main(["--check", "--repo-root", str(no_git_repo)]) == 1


def test_linux_platform_tag_override_rejects_unversioned_linux_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Direct validation must reject unversioned and non-PEP-600 tags as well as lower glibc floors
    with pytest.raises(RuntimeError, match="manylinux_<major>_<minor>_x86_64"):
        linux_builder.validate_platform_tag_override("linux_x86_64", (2, 39))
    with pytest.raises(RuntimeError, match="manylinux_2_39_x86_64"):
        linux_builder.validate_platform_tag_override("linux_x86_64", (2, 39))
    for bad_tag in ("manylinux2014_x86_64", "musllinux_1_2_x86_64", "manylinux_2_38_x86_64"):
        with pytest.raises(RuntimeError):
            linux_builder.validate_platform_tag_override(bad_tag, (2, 39))

    # Equal or higher versioned manylinux tags still succeed
    linux_builder.validate_platform_tag_override("manylinux_2_39_x86_64", (2, 39))
    linux_builder.validate_platform_tag_override("manylinux_2_40_x86_64", (2, 39))

    repo = _make_synthetic_repo(tmp_path / "repo")
    tear_bin = _make_fake_tear_script(tmp_path / "tear")
    pbt_so = tmp_path / "libtear_pbt_ffi.so"
    pbt_so.write_bytes(b"FAKE_SO")

    monkeypatch.setattr(linux_builder, "preflight_linux_tools", lambda **_kw: None)
    monkeypatch.setattr(linux_builder, "verify_elf_x86_64", lambda _p: "X86-64")
    monkeypatch.setattr(linux_builder, "verify_manylinux_deps", lambda _p: ["libc.so.6"])
    monkeypatch.setattr(linux_builder, "verify_tear_binary_version", lambda _p, _v: None)
    monkeypatch.setattr(
        linux_builder,
        "detect_elf_glibc_version",
        lambda p: (2, 39) if p.name == "tear" else (2, 34),
    )
    monkeypatch.setattr(sys, "platform", "darwin")  # skip live Linux dlopen in this tag test

    # CLI must refuse --platform-tag linux_x86_64 both with and without --skip-binary-checks
    for extra_flags, out_name in (
        ([], "dist-linux-tag"),
        (["--skip-binary-checks"], "dist-linux-tag-skip-checks"),
    ):
        out_bad = tmp_path / out_name
        rc = linux_builder.main(
            [
                "--repo-root",
                str(repo),
                "--out-dir",
                str(out_bad),
                "--tear-bin",
                str(tear_bin),
                "--pbt-lib",
                str(pbt_so),
                "--platform-tag",
                "linux_x86_64",
                "--skip-build",
                *extra_flags,
            ]
        )
        err_out = capsys.readouterr().err
        assert rc == 2, f"expected exit 2 for --platform-tag linux_x86_64, got {rc} (stderr={err_out!r})"
        assert "linux_x86_64" in err_out
        assert "manylinux_<major>_<minor>_x86_64" in err_out
        assert not out_bad.exists() or list(out_bad.glob("*.whl")) == []

    # Equal and higher versioned manylinux_X_Y_x86_64 overrides continue to succeed
    for ok_tag in ("manylinux_2_39_x86_64", "manylinux_2_40_x86_64"):
        out_ok = tmp_path / f"dist-{ok_tag}"
        rc_ok = linux_builder.main(
            [
                "--repo-root",
                str(repo),
                "--out-dir",
                str(out_ok),
                "--tear-bin",
                str(tear_bin),
                "--pbt-lib",
                str(pbt_so),
                "--platform-tag",
                ok_tag,
                "--skip-build",
            ]
        )
        capsys.readouterr()
        assert rc_ok == 0
        assert (out_ok / f"tear_cli-0.4.0-py3-none-{ok_tag}.whl").is_file()
        assert (out_ok / f"tear_pbt-0.4.0-py3-none-{ok_tag}.whl").is_file()


def test_tear_cli_symlink_parent_traversal_matches_os_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name != "posix":
        pytest.skip("POSIX symlink semantics test")

    cwd_dir = tmp_path / "work"
    current_dir = cwd_dir / "current"
    current_bin = current_dir / "bin"
    current_bin.mkdir(parents=True)

    _make_fake_tear_script(cwd_dir / "tear", version="0.3.1")
    new_tear = _make_fake_tear_script(current_dir / "tear", version="0.4.0")
    (cwd_dir / "alias").symlink_to("current/bin")
    (cwd_dir / "broken_alias").symlink_to("no_such_dir")

    # Symlink followed by '..' in relative and absolute TEAR_BIN overrides
    for raw_override in (
        "./alias/../tear",
        "alias/../tear",
        str(cwd_dir / "alias" / ".." / "tear"),
    ):
        monkeypatch.chdir(cwd_dir)
        monkeypatch.setenv("TEAR_BIN", raw_override)
        resolved = tear_cli.binary_path()
        assert resolved.is_absolute()
        assert resolved.resolve() == new_tear.resolve(), (
            f"TEAR_BIN={raw_override!r} resolved to {resolved}, expected {new_tear}"
        )

        env = {
            "PATH": "/usr/bin:/bin",
            "TEAR_BIN": raw_override,
            "PYTHONPATH": str(CLI_SRC_DIR),
        }
        main_proc = subprocess.run(
            [sys.executable, "-c", "import tear_cli; raise SystemExit(tear_cli.main(['--version']))"],
            cwd=cwd_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert main_proc.stdout.strip() == "tear 0.4.0"

        mod_proc = subprocess.run(
            [sys.executable, "-m", "tear_cli", "--version"],
            cwd=cwd_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert mod_proc.stdout.strip() == "tear 0.4.0"

    # Broken symlink or missing directory followed by `..` must NOT fall back to cwd/tear
    monkeypatch.chdir(cwd_dir)
    for bad_override in ("./broken_alias/../tear", "./missing_dir/../tear"):
        monkeypatch.setenv("TEAR_BIN", bad_override)
        with pytest.raises(FileNotFoundError, match="TEAR_BIN"):
            tear_cli.binary_path()

    # PATH entry containing symlink/.. also resolves via OS traversal rather than lexical collapse
    monkeypatch.chdir(cwd_dir)
    monkeypatch.delenv("TEAR_BIN", raising=False)
    monkeypatch.setattr(tear_cli, "_candidate_script_dirs", lambda: [tmp_path / "empty-scripts"])
    monkeypatch.setenv("PATH", f"./alias/..{os.pathsep}/usr/bin{os.pathsep}/bin")
    path_resolved = tear_cli.binary_path()
    assert path_resolved.is_absolute()
    assert path_resolved.resolve() == new_tear.resolve()

    # Venv symlinked bin/python3 must still prefer venv/bin/tear over base interpreter's bin/tear
    base_bin = tmp_path / "base" / "bin"
    venv_root = tmp_path / "venv"
    venv_bin = venv_root / "bin"
    base_bin.mkdir(parents=True)
    venv_bin.mkdir(parents=True)
    base_py = base_bin / "python3"
    base_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    base_py.chmod(0o755)
    _make_fake_tear_script(base_bin / "tear", version="0.3.1")
    venv_tear = _make_fake_tear_script(venv_bin / "tear", version="0.4.0")
    venv_py = venv_bin / "python3"
    venv_py.symlink_to(base_py)

    monkeypatch.undo()
    monkeypatch.delenv("TEAR_BIN", raising=False)
    monkeypatch.setattr(tear_cli, "_is_user_install", lambda: False)
    monkeypatch.setattr(sysconfig, "get_path", lambda _name, *_a, **_kw: str(tmp_path / "no-scripts"))
    monkeypatch.setattr(sys, "executable", str(venv_py))
    monkeypatch.setattr(sys, "prefix", str(venv_root))
    venv_resolved = tear_cli.binary_path()
    assert venv_resolved.is_absolute()
    assert venv_resolved.resolve() == venv_tear.resolve()


def test_tear_cli_preserves_shim_argv0_and_rejects_loops_and_file_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name != "posix":
        pytest.skip("POSIX symlink semantics test")

    bin_dir = tmp_path / "bin"
    shims_dir = tmp_path / "shims"
    empty_cwd = tmp_path / "empty"
    bin_dir.mkdir()
    shims_dir.mkdir()
    empty_cwd.mkdir()

    # Multi-call dispatcher (like mise/busybox) that requires basename(argv[0]) == "tear".
    dispatcher = bin_dir / "dispatcher"
    dispatcher.write_text(
        '#!/bin/sh\n'
        'name=$(basename "$0")\n'
        'if [ "$name" = "tear" ]; then\n'
        '  echo "tear 0.4.0"\n'
        '  exit 0\n'
        'fi\n'
        'echo "dispatcher error: $name" >&2\n'
        'exit 1\n',
        encoding="utf-8",
    )
    dispatcher.chmod(0o755)
    shim_tear = shims_dir / "tear"
    shim_tear.symlink_to(dispatcher)

    # 1. TEAR_BIN pointing directly to the shim (absolute and relative) must preserve argv[0].
    for raw_override, run_cwd in (
        (str(shim_tear), empty_cwd),
        ("./shims/tear", tmp_path),
    ):
        monkeypatch.chdir(run_cwd)
        monkeypatch.setenv("TEAR_BIN", raw_override)
        resolved = tear_cli.binary_path()
        assert resolved.is_absolute()
        assert resolved.name == "tear"
        assert resolved == shim_tear.absolute()
        assert tear_cli.main(["--version"], exec_process=False) == 0

        env = {
            "PATH": "/usr/bin:/bin",
            "TEAR_BIN": raw_override,
            "PYTHONPATH": str(CLI_SRC_DIR),
        }
        main_proc = subprocess.run(
            [sys.executable, "-c", "import tear_cli; raise SystemExit(tear_cli.main(['--version']))"],
            cwd=run_cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert main_proc.stdout.strip() == "tear 0.4.0"

        mod_proc = subprocess.run(
            [sys.executable, "-m", "tear_cli", "--version"],
            cwd=run_cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert mod_proc.stdout.strip() == "tear 0.4.0"

    # 2. Bare TEAR_BIN=tear resolved via PATH=<shims>:... must preserve shims/tear argv[0].
    path_with_shims = f"{shims_dir}{os.pathsep}/usr/bin{os.pathsep}/bin"
    monkeypatch.chdir(empty_cwd)
    monkeypatch.setenv("PATH", path_with_shims)
    monkeypatch.setenv("TEAR_BIN", "tear")
    resolved_via_path = tear_cli.binary_path()
    assert resolved_via_path.is_absolute()
    assert resolved_via_path.name == "tear"
    assert resolved_via_path == shim_tear.absolute()
    assert tear_cli.main(["--version"], exec_process=False) == 0

    env_bare = {
        "PATH": path_with_shims,
        "TEAR_BIN": "tear",
        "PYTHONPATH": str(CLI_SRC_DIR),
    }
    bare_main_proc = subprocess.run(
        [sys.executable, "-c", "import tear_cli; raise SystemExit(tear_cli.main(['--version']))"],
        cwd=empty_cwd,
        env=env_bare,
        capture_output=True,
        text=True,
        check=True,
    )
    assert bare_main_proc.stdout.strip() == "tear 0.4.0"

    bare_mod_proc = subprocess.run(
        [sys.executable, "-m", "tear_cli", "--version"],
        cwd=empty_cwd,
        env=env_bare,
        capture_output=True,
        text=True,
        check=True,
    )
    assert bare_mod_proc.stdout.strip() == "tear 0.4.0"

    # 3. Unset TEAR_BIN resolved via PATH=<shims>:... also preserves shims/tear argv[0].
    monkeypatch.delenv("TEAR_BIN", raising=False)
    monkeypatch.setattr(tear_cli, "_candidate_script_dirs", lambda: [tmp_path / "no-scripts"])
    resolved_default = tear_cli.binary_path()
    assert resolved_default == shim_tear.absolute()
    assert resolved_default.name == "tear"

    # 4. Symlink loop and regular-file parent traversal must raise FileNotFoundError
    # (never RuntimeError or lexical fallback to cwd/tear).
    trap_cwd = tmp_path / "trap"
    trap_cwd.mkdir()
    _make_fake_tear_script(trap_cwd / "tear", version="0.3.1")
    (trap_cwd / "loop").symlink_to("loop")
    (trap_cwd / "regular_file").write_text("not a directory\n", encoding="utf-8")

    monkeypatch.chdir(trap_cwd)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    for bad_override in (
        "./loop",
        str(trap_cwd / "loop"),
        "loop",
        "./regular_file/../tear",
        str(trap_cwd / "regular_file" / ".." / "tear"),
    ):
        monkeypatch.setenv("TEAR_BIN", bad_override)
        with pytest.raises(FileNotFoundError, match="TEAR_BIN"):
            tear_cli.binary_path()

    monkeypatch.delenv("TEAR_BIN", raising=False)
    monkeypatch.setattr(
        tear_cli,
        "_candidate_script_dirs",
        lambda: [trap_cwd / "loop", trap_cwd / "regular_file" / ".."],
    )
    monkeypatch.setattr(tear_cli.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="could not find"):
        tear_cli.binary_path()


