# Python test target discovery

How `tear test` finds and starts Python whole-app tests without `--host`, why folder discovery uses `*.tear.py`, and how tear picks the active Python interpreter.

## 1. File naming rule (`*.tear.py`)

`tear test` distinguishes between an explicit file path and a folder search:

- **Explicit file (`tear test path/to/file.py`):** any `.py` file named on the command line is accepted directly and run as a `tear_host` script.
- **Folder search (`tear test <folder>` and bare `tear test`):** only files matching `*.tear.py` (excluding hidden names starting with `.`) are discovered and started. During folder search, a symlink named `*.tear.py` is followed only when its resolved target file is also named `*.tear.py`, so an alias can never run an ordinary Python script. Non-UTF-8 file paths fail explicitly instead of falling back to lossy conversion.

### Why `*.tear.py`

1. **Consistent with tear's other languages.** TypeScript tests already use `*.tear.ts`, `*.tear.tsx`, `*.tear.jsx`, and `*.system.ts`. Using `*.tear.py` gives every language with file-based discovery the same `.tear.<ext>` marker.
2. **Never matches ordinary Python modules or pytest/unittest suites.** Because `.` is not valid in a Python identifier, no importable module in an existing Python project is ever named `*.tear.py`. `tear test <folder>` will never accidentally execute application scripts (`app.py`, `service.py`, `setup.py`, `manage.py`), pytest files (`test_*.py`, `*_test.py`, `conftest.py`), or unittest files (`test*.py`). Conversely, pytest's default patterns (`test_*.py` and `*_test.py`) and unittest's (`test*.py`) do not collect `<name>.tear.py` (avoid prefixing tear files with `test_`).
3. **Why alternatives were rejected:**
   - **`*_tear.py`:** valid as a Python module name, but collides with real filenames in Python repositories — most notably `test_tear.py` in projects that use `tear_pbt` under pytest, as well as ordinary English names such as `wear_and_tear.py` or `setup_tear.py`.
   - **`tear_*.py`:** collides with helper modules or packages in projects using tear (such as `tear_helpers.py` or `tear_setup.py`).
   - **`*_host.py`:** "host" is a common domain noun in Python services (`db_host.py`, `ssh_host.py`, `virtual_host.py`).
   - **All `*.py` files:** running arbitrary `.py` files on folder discovery is unsafe and would execute helper modules and pytest files.

### Trade-off

Because `.` is Python's package separator, a `*.tear.py` file cannot be imported with a plain `import foo.tear` statement. This matches how tear treats `*.tear.ts` and Rust `src/main.rs`: a `*.tear.py` file is a top-level test entrypoint, while reusable application and helper code lives in regular `.py` modules alongside it (Python automatically adds the script's directory to `sys.path[0]`). When an in-process unit test wants to load a `*.tear.py` entrypoint directly, `importlib.util.spec_from_file_location` loads it cleanly.

## 2. Folder discovery, isolation, and missing Python setup

Python discovery is layered beside tear's existing target selection without changing existing behavior:

- **Rust crate folders stay Rust-only.** Passing a directory whose `Cargo.toml` depends on `tear-host` runs only that crate, even if the directory also contains TypeScript or Python files.
- **Bare `tear test` keeps its existing search.** It finds the same TypeScript, system, component, and Rust targets as before with the same skipped directories, and adds `*.tear.py` files beside them (four folders deep).
- **Generic folder targets (`tear test <folder>`).** A directory that is not a Rust `tear-host` crate is searched four folders deep for TypeScript (`*.tear.ts`, `*.system.ts`, `*.tear.tsx`, `*.tear.jsx`), Python (`*.tear.py`), and Rust `[package]` crates depending on `tear-host` (virtual workspaces without `[package]` are skipped). Passing both a folder and a file inside it runs that target once.
- **Python-only skipped directories.** Python discovery skips hidden directories (`.git`, `.venv`, `.tox`, `.nox`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.eggs`), `node_modules`, `target`, `fixtures`, `alpha`, `__pycache__`, `venv`, `*.egg-info`, and any directory containing `pyvenv.cfg` or `conda-meta/` (including when that directory is the search root itself, such as `examples/`). These Python-specific exclusions apply only to Python discovery so existing TypeScript discovery is unchanged.
- **Missing or unusable Python setup never stops other tests.** Discovered `*.tear.py` files are only inspected for `--test` ids not already found in other targets, so if every requested `--test` id is satisfied elsewhere, no discovered Python file is started (explicitly named `.py` files are still always inspected). When a folder or bare search needs discovered `*.tear.py` files alongside tests in other languages, tear checks once that Python can start (importing nothing): if Python cannot be resolved, fails to start (such as an unconfigured `pyenv` shim exiting 127), or times out, all discovered Python files are skipped with that reason. Otherwise each discovered `*.tear.py` file is started directly: if it exits before replying with a single traceback ending in `No module named 'tear_host'`, that file is skipped with the missing-`tear_host` reason and the other tests decide the exit code (reported in human output and under `"skipped"` in `--json`). Any other failure — including a broken or incompatible `tear_host`, an empty `tear_host/` directory, a hang, or broken test code — is an error naming the file (exit 3), never a skip. Naming a Python file directly, or searching a folder where only Python tests exist, still exits with status 3.

## 3. Interpreter selection, working directory, and replay paths

`crates/tear-cli/src/python_host.rs` resolves the Python executable in order:

1. `TEAR_PYTHON`, if set and non-empty (explicit override, matching `TEAR_BUN` and `TEAR_NODE`).
2. Active virtual environment (`VIRTUAL_ENV`): `<VIRTUAL_ENV>/bin/python3`, then `<VIRTUAL_ENV>/bin/python` on Unix (`Scripts/python.exe`, then `Scripts/python3.exe` on Windows). This covers both activated virtual environments and `uv run tear test ...`.
3. Direct virtual-environment invocation of `tear`: when the invoked `tear` path (`argv[0]`, resolved via `cwd` or `PATH` **without following symlinks**) sits inside `<venv>/bin/` (or `<venv>/Scripts/` on Windows) next to `../pyvenv.cfg`, tear uses that environment's Python. Not following symlinks ensures invoking `.venv/bin/tear` directly uses `.venv`, while symlink shims installed by `uv tool` or `pipx` in a shared bin directory do not capture the tool's private venv ahead of active `conda` or `pyenv` environments.
4. Active Conda environment (`CONDA_PREFIX`): `<CONDA_PREFIX>/bin/python3` / `python` on Unix (`<CONDA_PREFIX>/python.exe` / `python3.exe` on Windows).
5. `PATH`, searching each directory for `python3` then `python` on Unix (`python.exe` then `python3.exe` on Windows), which also picks up `pyenv` shims and single-Python installs.

Three runtime details:

- **Symlinks on the interpreter path are never canonicalized.** PEP 405 virtual environments locate `../pyvenv.cfg` relative to `argv[0]` before resolving symlinks; canonicalizing `.venv/bin/python3` to the base interpreter would drop the virtual environment's `site-packages`.
- **The child inherits tear's working directory.** Python always places the script's parent directory on `sys.path[0]`, so sibling imports (like `from service import ...`) work from any directory, while inheriting the caller's working directory keeps relative `PYTHONPATH` values (such as `PYTHONPATH=hosts/python/src`) working as expected.
- **Replay paths preserve user spelling.** Printed replay commands keep the path as named (retaining `./` before names starting with `-`, preserving symlink names, and shell-quoting spaces).

## 4. Known limits

- With any target (including `--host`), a bare test id ending in `.py` is parsed as a file target and must be passed with `--test <ID>`.
- `--replay` without a target needs a target or `--test` name once a folder holds more than one test.
- A replay command printed under `uv run tear test ...` prints `tear test ...` and needs `uv run` in front again when `tear` is not installed on `PATH`.
- Folder and no-target discovery searches four folders deep; deeper files can still be passed by path.
