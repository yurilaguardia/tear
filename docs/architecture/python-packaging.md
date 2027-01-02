# Python packaging and wheel distribution

How tear packages its Python libraries and native CLI binary into four version-aligned wheels, how the `tear` command reaches Python users with zero interpreter startup overhead, and how macOS arm64 and Linux x86_64 wheels are built using only the Python standard library and the host OS toolchain.

## 1. Four distributions, one version

All four Python distributions track `crates/tear-cli/Cargo.toml` in lockstep (currently `0.4.0`):

| Distribution | Source | Wheel tag | Runtime deps | Contents |
|---|---|---|---|---|
| `tear` | `python/` | `py3-none-any` | `tear-pbt==<v>`, `tear-host==<v>`, `tear-cli==<v>` | Pure-Python meta-package pinning the other three in lockstep so wire protocol and FFI ABI versions cannot drift. |
| `tear-pbt` | `pbt/python/` | `py3-none-<platform>` | none | Pure-Python `tear_pbt` package + `_core/libtear_pbt_ffi.{dylib,so}` (~350 KiB compressed). |
| `tear-host` | `hosts/python/` | `py3-none-any` | none | Pure-Python `tear_host` host-protocol v4 helper. Installs on any platform, including remote or dial-in hosts without a prebuilt CLI. |
| `tear-cli` | `python/cli/` | `py3-none-<platform>` | none | Native `tear` executable in `tear_cli-<v>.data/scripts/tear` (mode `0o755`) + tiny `tear_cli` helper module (`binary_path()`, `python -m tear_cli`). |

Users who want the complete Python workflow install `tear` (`pip install tear` or `uv add tear`) and get property testing, the host helper, and the `tear` CLI at the exact same version. Users who only want property-based testing under `pytest` or `unittest` install `tear-pbt` alone without pulling the CLI binary, and remote hosts that dial into an external `tear` runner install `tear-host` alone on any OS or architecture.

This follows the split in `npm/scripts/stage-release.ts` (top-level meta-package pinning exact versions of platform CLI packages, checked against `crates/tear-cli/Cargo.toml`), adapted to Python's wheel tags and pure-vs-platform distribution model.

## 2. How the `tear` CLI reaches Python users

`tear-cli` places the native Rust binary directly at `tear_cli-<version>.data/scripts/tear` inside the wheel with Unix mode `0o100755` (the PEP 427 pattern used by `ruff` and `uv`):

- **`pip install`, `uv add`, `uv run tear`, and `uv tool install`** unpack `.data/scripts/tear` directly into the environment's `bin/` (or `Scripts/`) directory and preserve its executable bit. Running `tear` executes the native binary directly with zero Python startup overhead.
- **`tear_cli.binary_path()`** lets Python tools and test harnesses locate the binary reliably regardless of whether the environment's `bin/` is on `PATH`. It always returns an absolute path and checks, in order: `TEAR_BIN` (resolving relative paths such as `./tear` against the current working directory and bare names against the working directory then `PATH`); if `tear_cli` itself was imported from the user site-packages directory (such as after `pip install --user`), the user-scheme scripts directory first; then `sysconfig.get_path("scripts")`, `Path(sys.executable).parent` (before resolving symlinks, so venv interpreters find the venv's `bin/tear`), `sys.prefix/bin`, the user-scheme scripts directory (when not already checked first), and `PATH`.
- **`python -m tear_cli ...`** forwards to `binary_path()` using `os.execv` on POSIX (replacing the process cleanly so signals, TTYs, and exit codes behave identically to invoking `tear` directly) and `subprocess.run` as a fallback elsewhere.

## 3. Stdlib-only PEP 427 wheel builder

`python/scripts/_wheel_builder.py` builds wheels using only the Python `>= 3.11` standard library (`zipfile`, `hashlib`, `base64`, `csv`, `tomllib`, `subprocess`, `pathlib`). No third-party Python build backend (`build`, `wheel`, `setuptools`, `hatchling`, `auditwheel`, `maturin`) is required on a build host.

Wheel assembly in `_wheel_builder.py` satisfies PEP 427 and is byte-for-byte deterministic for fixed input binaries (note that `tear` CLI binary bytes can still differ across clean checkout paths because existing Rust code embeds build-time paths):

- Fixed zip timestamps (`2026-01-01 00:00:00`), deterministic sorted entry order, explicit Unix permissions (`0o100755` for executables and shared libraries, `0o100644` for regular files).
- Core Metadata 2.1 `.dist-info/METADATA` (with `Name`, `Version`, `Summary`, `License`, `Requires-Python`, `Requires-Dist`, and `README.md` body when present).
- `.dist-info/WHEEL` with `Wheel-Version: 1.0`, `Generator: tear-wheel-builder`, `Root-Is-Purelib: true` for `py3-none-any` (`tear`, `tear-host`) and `false` for platform wheels (`tear-pbt`, `tear-cli`).
- `.dist-info/licenses/LICENSE` copied from the repository root `LICENSE`.
- `.dist-info/RECORD` listing every member's unpadded urlsafe base64 SHA-256 digest and byte length, ending with `RECORD,,`.
- Strict filtering: `__pycache__/`, `*.pyc`, `*.pyo`, `.DS_Store`, `tests/`, `*.egg-info/`, stray `*.dist-info/`, cache directories (`.mypy_cache/`, `.ruff_cache/`, `.pytest_cache/`), and non-target native libraries (`.dylib`, `.so`, `.dll`, `.pyd`) are stripped when collecting Python sources, and only the explicitly built target native library is added to `tear_pbt/_core/`. A Linux `tear-pbt` wheel can never accidentally include a checked-in macOS `.dylib`, or vice versa.
- Post-build self-verification (`verify_wheel`) re-reads every written `.whl` and validates zip integrity, `WHEEL`/`METADATA` headers, `RECORD` digests and sizes, forbidden files and stray `.egg-info`/`.dist-info` directories, and executable mode bits.

## 4. Platform tags and build scripts

Both native components (`tear` and `libtear_pbt_ffi`) have no CPython C-API dependency: `tear` is a standalone native binary and `libtear_pbt_ffi` is loaded via stdlib `ctypes` over the versioned C ABI (`docs/architecture/pbt-bindings.md`). That gives both platform wheels the `py3-none-<platform>` tag: one wheel per OS/architecture works across CPython 3.11–3.14.

### macOS arm64 (`python/scripts/build_macos_arm64.py`)

- Requires only Python `>= 3.11`, Rust `1.98.1` (`aarch64-apple-darwin`), and Apple Command Line Tools (`clang`, `lipo`, `otool`).
- Sets `MACOSX_DEPLOYMENT_TARGET=11.0` when compiling both `tear-cli` (and its embedded `tear-det` helpers) and `libtear_pbt_ffi.dylib` (staged in a temporary directory via `pbt/python/scripts/build_core.py --output` so the git tree stays clean).
- Verifies `lipo -archs` reports `arm64`, `otool -L` links only `/usr/lib/` and `/System/Library/` (plus self `@rpath/libtear_pbt_ffi.dylib`, rejecting any Homebrew or `/usr/local` dylib), `tear --version` matches `crates/tear-cli/Cargo.toml`, and `verify_pbt_lib_abi` confirms `libtear_pbt_ffi.dylib` exports the expected `tear_pbt_abi_version()` when running on macOS arm64.
- Emits all four wheels into `python/dist/macos-arm64/` with platform tag `macosx_11_0_arm64`.

### Linux x86_64 (`python/scripts/build_linux_x86_64.py`)

- Designed to run on a fresh x86_64 Ubuntu host (Ubuntu 22.04 or 24.04) with only Python `>= 3.11`, Rust `1.98.1`, and `build-essential` (`cc` + `readelf`).
- Preflights `cc`, `readelf`, `rustc`, and `cargo` with concrete install commands if any tool is missing.
- Builds `tear-cli` in a dedicated Cargo target directory (`target/python-wheels-linux-x86_64`) and stages `libtear_pbt_ffi.so` in a temporary directory via `build_core.py --output`.
- Verifies both ELF binaries via `readelf`:
  - `readelf -h`: machine is `x86-64`.
  - `readelf -d`: `DT_NEEDED` entries contain only PEP 600 baseline system libraries (`libc.so.6`, `libm.so.6`, `libdl.so.2`, `libpthread.so.0`, `librt.so.1`, `libgcc_s.so.1`, `ld-linux-x86-64.so.2`). Any extra shared library (for example `libssl.so.3` or `libstdc++.so.6`) fails the build.
  - `readelf --version-info`: finds the highest required `GLIBC_<major>.<minor>` symbol version across both `tear` and `libtear_pbt_ffi.so`, applies a floor of `2.17`, and emits the honest PEP 600 tag `manylinux_<major>_<minor>_x86_64` (for example `manylinux_2_34_x86_64` observed on Ubuntu 22.04, or `manylinux_2_39_x86_64` on Ubuntu 24.04). An explicit versioned `manylinux_<major>_<minor>_x86_64` `--platform-tag` override is supported as long as it is at or above the detected symbol floor (unversioned tags such as `linux_x86_64` are rejected).
- Verifies `tear --version` matches `crates/tear-cli/Cargo.toml`, runs `verify_pbt_lib_abi` on `libtear_pbt_ffi.so` when executing on Linux x86_64, and emits all four wheels into `python/dist/linux-x86_64/`.

## 5. Alternatives considered and rejected

- **Single monolithic platform wheel.** Rejected because it would force `tear-pbt`-only users to download the full multi-megabyte `tear` CLI binary and would prevent installing pure-Python `tear-host` on platforms that do not have a prebuilt CLI wheel.
- **`console_scripts`-only Python entry point wrapping a binary in `site-packages`.** Rejected because spawning Python before `exec` adds ~20–40 ms of interpreter startup to every `tear` call and complicates signal/TTY forwarding. Placing the binary in `.data/scripts/tear` gives native direct invocation while `tear_cli` still covers programmatic lookup and `python -m tear_cli`.
- **Running `@anomaly/tear/pbt`'s WebAssembly core via `wasmtime`.** Rejected in `docs/architecture/pbt-bindings.md`: Python has no built-in Wasm runtime, so `wasmtime` would still pull a ~15–25 MiB platform wheel (vs ~350 KiB compressed for `tear-pbt`), with slower boundary calls and compilation overhead.
- **Bundling the `tear` CLI inside `tear-pbt`.** Rejected because property-based testing runs purely inside `pytest`/`unittest` with no CLI needed; separating `tear-cli` keeps `tear-pbt` small and independent.
- **Requiring `hatchling`/`maturin`/`auditwheel` to assemble wheels.** Rejected because our native artifacts are already compiled by Cargo with zero non-system dynamic dependencies. A small stdlib PEP 427 builder + `readelf`/`otool` verification is deterministic, auditable, and works offline on any clean Linux or macOS machine with Python 3.11+.

## 6. Version-alignment discipline

`crates/tear-cli/Cargo.toml` is the single source of truth for the release version. Running:

```sh
python3 python/scripts/_wheel_builder.py --check
```

validates that `python/pyproject.toml`, `python/cli/pyproject.toml`, `pbt/python/pyproject.toml`, and `hosts/python/pyproject.toml` (when present) all match `crates/tear-cli/Cargo.toml`, that `tear` pins exact `==<version>` dependencies on `tear-pbt`, `tear-host`, and `tear-cli`, that every package declares `license = "MIT"` and `requires-python = ">=3.11"`, and that no `.whl` files are committed to git (failing explicitly if `.git` exists and `git ls-files` is unavailable or exits non-zero). Both platform build scripts run this check before compiling.
