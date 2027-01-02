//! Python test files for `tear test`: each `*.tear.py` (or explicit `.py`) file runs directly
//! as a host process speaking host protocol v4 through `tear_host`.

use crate::output::{strip_verbatim_file_and_parent_if_equivalent, CliError, CliResult};
use crate::ts_worker::display_path;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use tear_run::HostCommand;

/// Whether a directory entry name is a discoverable Python test file (`*.tear.py`, not hidden).
pub fn is_python_test_name(name: &str) -> bool {
    !name.starts_with('.') && name.ends_with(".tear.py")
}

/// A Python test file and the interpreter that runs it.
#[derive(Clone, Debug)]
pub struct PythonHost {
    file: PathBuf,
    python: PathBuf,
    display: String,
}

impl PythonHost {
    /// Resolves `path` and the Python interpreter that will run it.
    pub fn load(path: &Path) -> CliResult<Self> {
        let file = std::fs::canonicalize(path)
            .map(strip_verbatim_file_and_parent_if_equivalent)
            .map_err(|e| CliError::new(format!("{}: {e}", path.display())))?;
        let display = display_path(&file);
        let python = resolve_python()?;
        Ok(Self {
            file,
            python,
            display,
        })
    }

    /// The file as a replay command or JSON report names it.
    pub fn display(&self) -> &str {
        &self.display
    }

    /// The host process command: `<python> <file>`, inheriting the caller's working directory so
    /// relative `PYTHONPATH` entries keep working while Python adds the script's directory to
    /// `sys.path[0]`.
    pub fn command(&self) -> HostCommand {
        HostCommand::new(self.python.clone()).arg(self.file.to_string_lossy())
    }

    /// Turns a `describe` failure from this Python host into a user-facing CLI error.
    pub fn describe_error(&self, err: String) -> CliError {
        if err.contains("No module named 'tear_host'")
            || err.contains("No module named \"tear_host\"")
        {
            return CliError::new(format!(
                "{}: Python ({}) cannot import 'tear_host'; install tear-host \
                 ('pip install tear-host', 'uv add tear-host', or 'pip install tear'), \
                 activate the virtual environment that has it, or run with 'uv run tear test ...'",
                self.display,
                self.python.display(),
            ));
        }
        CliError::new(format!("{}: {err}", self.display))
    }
}

fn resolve_python() -> CliResult<PathBuf> {
    let tear_python = std::env::var_os("TEAR_PYTHON");
    let virtual_env = std::env::var_os("VIRTUAL_ENV");
    let current_exe = std::env::current_exe().ok();
    let path_env = std::env::var_os("PATH");
    resolve_python_with(
        tear_python.as_deref(),
        virtual_env.as_deref(),
        current_exe.as_deref(),
        path_env.as_deref(),
    )
}

/// Resolves the Python interpreter without canonicalizing its path (PEP 405 virtual environment
/// detection depends on preserving the symlink `argv[0]`):
/// 1. `TEAR_PYTHON` (explicit path or command on `PATH`)
/// 2. `VIRTUAL_ENV` (`bin/python3` then `bin/python` on Unix; `Scripts/python.exe` then
///    `Scripts/python3.exe` on Windows)
/// 3. Sibling venv of `current_exe` (when `<exe_dir>/../pyvenv.cfg` is a file)
/// 4. `PATH` (`python3` then `python` on Unix; `python.exe` then `python3.exe` on Windows)
fn resolve_python_with(
    tear_python: Option<&OsStr>,
    virtual_env: Option<&OsStr>,
    current_exe: Option<&Path>,
    path_env: Option<&OsStr>,
) -> CliResult<PathBuf> {
    if let Some(raw) = tear_python.filter(|v| !v.is_empty()) {
        let raw_path = Path::new(raw);
        let has_sep = raw.to_string_lossy().chars().any(std::path::is_separator);
        if has_sep {
            if is_executable_file(raw_path) {
                return Ok(raw_path.to_path_buf());
            }
            return Err(CliError::new(format!(
                "TEAR_PYTHON={} is not an executable file",
                raw_path.display()
            )));
        }
        if let Some(found) = find_on_path(raw, path_env) {
            return Ok(found);
        }
        return Err(CliError::new(format!(
            "TEAR_PYTHON={} not found on PATH",
            raw_path.display()
        )));
    }

    if let Some(venv) = virtual_env.filter(|v| !v.is_empty()) {
        let bin_dir = venv_bin_dir(Path::new(venv));
        if let Some(found) = python_in_dir(&bin_dir) {
            return Ok(found);
        }
    }

    if let Some(exe_dir) = current_exe.and_then(Path::parent) {
        if exe_dir
            .parent()
            .is_some_and(|root| root.join("pyvenv.cfg").is_file())
        {
            if let Some(found) = python_in_dir(exe_dir) {
                return Ok(found);
            }
        }
    }

    if let Some(path_env) = path_env {
        for dir in std::env::split_paths(path_env) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            if let Some(found) = python_in_dir(&dir) {
                return Ok(found);
            }
        }
    }

    Err(CliError::new(
        "python3 not found; install Python 3.11+, activate a virtual environment, \
         or run with 'uv run tear test ...' (or set TEAR_PYTHON)",
    ))
}

fn venv_bin_dir(venv: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        venv.join("Scripts")
    }
    #[cfg(not(windows))]
    {
        venv.join("bin")
    }
}

fn python_names() -> &'static [&'static str] {
    #[cfg(windows)]
    {
        &["python.exe", "python3.exe"]
    }
    #[cfg(not(windows))]
    {
        &["python3", "python"]
    }
}

fn python_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in python_names() {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn find_on_path(name: &OsStr, path_env: Option<&OsStr>) -> Option<PathBuf> {
    let path_env = path_env?;
    for dir in std::env::split_paths(path_env) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        if Path::new(name).extension().is_none() {
            let exe = dir.join(format!("{}.exe", name.to_string_lossy()));
            if is_executable_file(&exe) {
                return Some(exe);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_file(path: &Path, executable: bool) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = if executable { 0o755 } else { 0o644 };
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        }
        #[cfg(not(unix))]
        let _ = executable;
    }

    #[test]
    fn python_test_name_matches_only_non_hidden_tear_py() {
        assert!(is_python_test_name("counter.tear.py"));
        assert!(is_python_test_name("a.b.tear.py"));
        assert!(!is_python_test_name(".tear.py"));
        assert!(!is_python_test_name(".hidden.tear.py"));
        assert!(!is_python_test_name("counter.py"));
        assert!(!is_python_test_name("test_counter.py"));
        assert!(!is_python_test_name("counter_test.py"));
        assert!(!is_python_test_name("test_tear.py"));
    }

    #[test]
    fn resolve_python_handles_tear_python_path_and_command() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let custom = bin_dir.join(python_names()[0]);
        make_file(&custom, true);

        let path_env = std::env::join_paths([&bin_dir]).unwrap();

        // Explicit path wins even when PATH is empty.
        let found = resolve_python_with(Some(custom.as_os_str()), None, None, None).unwrap();
        assert_eq!(found, custom);

        // Bare command name searches PATH.
        let bare = OsStr::new(python_names()[0]);
        let found = resolve_python_with(Some(bare), None, None, Some(&path_env)).unwrap();
        assert_eq!(found, custom);

        // Missing explicit path fails naming TEAR_PYTHON.
        let missing = tmp.path().join("nope/python3");
        let err = resolve_python_with(Some(missing.as_os_str()), None, None, Some(&path_env))
            .unwrap_err();
        assert!(err.message.contains("TEAR_PYTHON"), "{}", err.message);

        // Missing bare command fails naming TEAR_PYTHON.
        let err = resolve_python_with(
            Some(OsStr::new("definitely-no-such-python")),
            None,
            None,
            Some(&path_env),
        )
        .unwrap_err();
        assert!(err.message.contains("TEAR_PYTHON"), "{}", err.message);

        // Symlink path is preserved verbatim (never canonicalized).
        #[cfg(unix)]
        {
            let link = tmp.path().join("link-dir/python3");
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(&custom, &link).unwrap();
            let resolved = resolve_python_with(Some(link.as_os_str()), None, None, None).unwrap();
            assert_eq!(resolved, link);

            // Non-executable file is rejected on Unix.
            let non_exec = tmp.path().join("non-exec/python3");
            make_file(&non_exec, false);
            let err =
                resolve_python_with(Some(non_exec.as_os_str()), None, None, None).unwrap_err();
            assert!(err.message.contains("TEAR_PYTHON"), "{}", err.message);
        }
    }

    #[test]
    fn resolve_python_prefers_virtual_env_then_sibling_venv_then_path() {
        let tmp = tempfile::tempdir().unwrap();
        let venv = tmp.path().join("active-venv");
        let venv_py = venv_bin_dir(&venv).join(python_names()[0]);
        let sibling_root = tmp.path().join("sibling-venv");
        let sibling_dir = venv_bin_dir(&sibling_root);
        let sibling_exe = sibling_dir.join("tear");
        let sibling_py = sibling_dir.join(python_names()[0]);
        let path_dir = tmp.path().join("sys-bin");
        let path_py = path_dir.join(python_names()[1]);

        make_file(&sibling_py, true);
        make_file(&sibling_exe, true);
        make_file(&path_py, true);
        std::fs::write(sibling_root.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();

        #[cfg(unix)]
        {
            std::fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(&path_py, &venv_py).unwrap();
        }
        #[cfg(not(unix))]
        make_file(&venv_py, true);

        let path_env = std::env::join_paths([&path_dir]).unwrap();

        // 1. VIRTUAL_ENV beats sibling venv and PATH, preserving symlink path.
        let found = resolve_python_with(
            None,
            Some(venv.as_os_str()),
            Some(&sibling_exe),
            Some(&path_env),
        )
        .unwrap();
        assert_eq!(found, venv_py);

        // 2. Without VIRTUAL_ENV, sibling venv with pyvenv.cfg beats PATH.
        let found = resolve_python_with(None, None, Some(&sibling_exe), Some(&path_env)).unwrap();
        assert_eq!(found, sibling_py);

        // 3. Without pyvenv.cfg, sibling directory is ignored and PATH is used.
        std::fs::remove_file(sibling_root.join("pyvenv.cfg")).unwrap();
        let found = resolve_python_with(None, None, Some(&sibling_exe), Some(&path_env)).unwrap();
        assert_eq!(found, path_py);

        // 4. With nothing found, error is actionable.
        let err = resolve_python_with(None, None, None, Some(OsStr::new(""))).unwrap_err();
        assert!(err.message.contains("python3 not found"), "{}", err.message);
        assert!(err.message.contains("TEAR_PYTHON"), "{}", err.message);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_python_skips_non_executable_files_on_path() {
        let tmp = tempfile::tempdir().unwrap();
        let bad_dir = tmp.path().join("bad");
        let good_dir = tmp.path().join("good");
        make_file(&bad_dir.join("python3"), false);
        let good_py = good_dir.join("python3");
        make_file(&good_py, true);

        let path_env = std::env::join_paths([&bad_dir, &good_dir]).unwrap();
        let found = resolve_python_with(None, None, None, Some(&path_env)).unwrap();
        assert_eq!(found, good_py);
    }

    #[test]
    fn describe_error_explains_missing_tear_host() {
        let host = PythonHost {
            file: PathBuf::from("/tmp/app.tear.py"),
            python: PathBuf::from("/venv/bin/python3"),
            display: "app.tear.py".to_owned(),
        };
        for raw in [
            "ModuleNotFoundError: No module named 'tear_host'",
            "ModuleNotFoundError: No module named \"tear_host\"",
        ] {
            let err = host.describe_error(raw.to_owned());
            assert!(err.message.contains("app.tear.py"), "{}", err.message);
            assert!(err.message.contains("/venv/bin/python3"), "{}", err.message);
            assert!(
                err.message.contains("pip install tear-host"),
                "{}",
                err.message
            );
            assert!(err.message.contains("uv add tear-host"), "{}", err.message);
            assert!(err.message.contains("uv run tear test"), "{}", err.message);
        }

        let other = host.describe_error("syntax error".to_owned());
        assert_eq!(other.message, "app.tear.py: syntax error");
    }
}
