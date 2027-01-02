# Python test target discovery

How `tear test` finds and starts Python whole-app tests without `--host`, why folder discovery uses `*.tear.py`, and how tear picks the active Python interpreter.

## 1. File naming rule (`*.tear.py`)

`tear test` distinguishes between an explicit file path and a folder search:

- **Explicit file (`tear test path/to/file.py`):** any `.py` file named on the command line is accepted directly and run as a `tear_host` script.
- **Folder search (`tear test <folder>` and bare `tear test`):** only files matching `*.tear.py` (excluding hidden names starting with `.`) are discovered and started.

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

## 2. Directories skipped during folder discovery

Folder search walks up to four levels deep and discovers TypeScript (`*.tear.ts`, `*.system.ts`, `*.tear.tsx`, `*.tear.jsx`), Rust crates (`Cargo.toml` depending on `tear-host`), and Python (`*.tear.py`) targets together. To avoid descending into virtual environments, caches, or vendored trees, discovery skips:

- Hidden directories starting with `.` (`.git`, `.venv`, `.tox`, `.nox`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.eggs`).
- Standard non-test trees: `node_modules`, `target`, `fixtures`, `alpha`, `__pycache__`, `venv`, and any `*.egg-info` directory.
- Any directory containing `pyvenv.cfg` (PEP 405 virtual environments regardless of folder name, such as `env/`, `myenv/`, or `.venv/`) or `conda-meta/` (Conda environments).

## 3. Interpreter selection and working directory

`crates/tear-cli/src/python_host.rs` resolves the Python executable in order:

1. `TEAR_PYTHON`, if set and non-empty (explicit override, matching `TEAR_BUN` and `TEAR_NODE`).
2. Active virtual environment (`VIRTUAL_ENV`): `<VIRTUAL_ENV>/bin/python3`, then `<VIRTUAL_ENV>/bin/python` on Unix (`Scripts/python.exe`, then `Scripts/python3.exe` on Windows). This covers both activated virtual environments and `uv run tear test ...`.
3. Virtual environment sibling of the running `tear` binary: when `<exe_dir>/../pyvenv.cfg` exists, checks `<exe_dir>/python3` / `python` (Unix) or `python.exe` / `python3.exe` (Windows), so invoking `.venv/bin/tear test ...` without activating the environment still uses that environment's Python.
4. `PATH`, searching each directory for `python3` then `python` on Unix (`python.exe` then `python3.exe` on Windows).

Two details matter for Python environments:

- **Symlinks on the interpreter path are never canonicalized.** PEP 405 virtual environments locate `../pyvenv.cfg` relative to `argv[0]` before resolving symlinks; canonicalizing `.venv/bin/python3` to the base interpreter would drop the virtual environment's `site-packages`.
- **The child inherits tear's working directory.** Python always places the script's parent directory on `sys.path[0]`, so sibling imports (like `from service import ...`) work from any directory, while inheriting the caller's working directory keeps relative `PYTHONPATH` values (such as `PYTHONPATH=hosts/python/src`) working as expected.
