//! Python test files for `tear test`: each `*.tear.py` (or explicit `.py`) file runs directly
//! as a host process speaking host protocol v4 through `tear_host`.

use crate::output::{strip_verbatim_prefix, CliError, CliResult};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_run::{default_call_timeout, HostCommand};

const PY_NAMES: &[&str] = if cfg!(windows) {
    &["python.exe", "python3.exe"]
} else {
    &["python3", "python"]
};

const SETUP_CHECK: &str = "import sys; p=sys.path[:1]==['']; p and sys.path.pop(0); import os\nd=os.path.abspath(sys.argv[1]); p and sys.path.insert(0,d); pre=d if d.endswith(os.sep) else d+os.sep\ntry:\n from tear_host import serve_tests\nexcept BaseException as e:\n fs=[getattr(m,'__file__',None) for m in sys.modules.values()]+[getattr(e,'filename',None)]\n tb=e.__traceback__\n while tb: fs.append(tb.tb_frame.f_code.co_filename); tb=tb.tb_next\n if any(isinstance(f,str) and not f.startswith('<') and os.path.abspath(f).startswith(pre) for f in fs): sys.exit(0)\n raise";

pub fn is_python_test_os_name(name: &OsStr) -> bool {
    if let Some(s) = name.to_str() {
        return !s.starts_with('.') && s.ends_with(".tear.py");
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let b = name.as_bytes();
        !b.starts_with(b".") && b.ends_with(b".tear.py")
    }
    #[cfg(not(unix))]
    false
}

pub fn is_python_env_dir(path: &Path) -> bool {
    path.join("pyvenv.cfg").is_file() || path.join("conda-meta").is_dir()
}

pub fn display_python_path(path: &Path) -> String {
    display_python_path_in(path, std::env::current_dir().ok().as_deref())
}

fn display_python_path_in(path: &Path, cwd: Option<&Path>) -> String {
    let clean = strip_verbatim_prefix(path.to_path_buf());
    let rel = cwd
        .filter(|d| d.parent().is_some())
        .and_then(|d| clean.strip_prefix(d).ok())
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&clean);
    let rel = rel
        .strip_prefix(".")
        .ok()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(rel);
    let text = rel.to_string_lossy();
    if text.starts_with('-') {
        format!("./{text}")
    } else {
        text.into_owned()
    }
}

/// Per-script-folder setup cache for discovered Python tests; timeouts and missing/unrunnable
/// interpreters are cached globally so a hanging `python3` is waited for only once.
#[derive(Default)]
pub struct PythonSetupCache {
    fatal: Option<String>,
    by_dir: HashMap<PathBuf, Result<PathBuf, String>>,
    pub elapsed: Duration,
}

impl PythonSetupCache {
    pub fn check(&mut self, script: &Path) -> Result<PathBuf, String> {
        if let Some(err) = &self.fatal {
            return Err(err.clone());
        }
        let p = std::fs::canonicalize(script).unwrap_or_else(|_| script.to_path_buf());
        let dir = p.parent().unwrap_or(Path::new(".")).to_path_buf();
        if let Some(cached) = self.by_dir.get(&dir) {
            return cached.clone();
        }
        let py = match resolve_python() {
            Ok(py) => py,
            Err(e) => return self.set_fatal(e.message),
        };
        let (pd, to) = (py.display().to_string(), default_call_timeout());
        let args = [OsStr::new("-c"), OsStr::new(SETUP_CHECK), dir.as_os_str()];
        let t = std::time::Instant::now();
        let run = crate::doctor::run_with_timeout(&py, &args, to);
        self.elapsed += t.elapsed();
        let out = match run {
            Ok(Some(out)) => out,
            Ok(None) => {
                return self.set_fatal(format!(
                    "Python ({pd}) setup check timed out after {}",
                    format_setup_timeout(to)
                ))
            }
            Err(e) => return self.set_fatal(format!("can't run Python ({pd}): {e}")),
        };
        let res = if out.status.success() {
            Ok(py)
        } else {
            let err = String::from_utf8_lossy(&out.stderr);
            let out_s = String::from_utf8_lossy(&out.stdout);
            let d = match err.trim() {
                "" => out_s.trim(),
                s => s,
            };
            Err(if is_missing_tear_host(&err) {
                missing_tear_host_msg(&py)
            } else if d.is_empty() {
                format!("can't run Python ({pd}): exited with {}", out.status)
            } else {
                format!("can't run Python ({pd}): {d}")
            })
        };
        self.by_dir.insert(dir, res.clone());
        res
    }

    fn set_fatal(&mut self, msg: String) -> Result<PathBuf, String> {
        self.fatal = Some(msg.clone());
        Err(msg)
    }
}

fn format_setup_timeout(d: Duration) -> String {
    if d.subsec_nanos() == 0 {
        let s = d.as_secs();
        format!("{s} second{}", if s == 1 { "" } else { "s" })
    } else {
        format!("{} ms", d.as_millis())
    }
}

pub fn validate_utf8_path(path: &Path) -> CliResult<&str> {
    path.to_str()
        .ok_or_else(|| CliError::new(format!("{}: path is not valid UTF-8", path.display())))
}

#[derive(Debug)]
pub struct PythonHost {
    pub command: HostCommand,
    pub display: String,
    python: PathBuf,
}

impl PythonHost {
    pub fn load(path: &Path, cached: Option<&Path>) -> CliResult<Self> {
        validate_utf8_path(path)?;
        std::fs::metadata(path).map_err(|e| CliError::new(format!("{}: {e}", path.display())))?;
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let file = validate_utf8_path(&abs)?.to_owned();
        let python = match cached {
            Some(p) => p.to_path_buf(),
            None => resolve_python()?,
        };
        Ok(Self {
            command: HostCommand::new(python.clone()).arg(file),
            display: display_python_path(path),
            python,
        })
    }

    pub fn describe_error(&self, err: String) -> CliError {
        if is_missing_tear_host(&err) {
            return CliError::new(format!(
                "{}: {}",
                self.display,
                missing_tear_host_msg(&self.python)
            ));
        }
        if err.contains("exited with exit status: 0 before replying") {
            return CliError::new(format!(
                "{}: exited without speaking tear's host protocol (call serve_tests(...) from tear_host)",
                self.display
            ));
        }
        CliError::new(format!("{}: {err}", self.display))
    }
}

fn is_missing_tear_host(s: &str) -> bool {
    s.contains("No module named 'tear_host'") || s.contains("No module named \"tear_host\"")
}

fn missing_tear_host_msg(py: &Path) -> String {
    format!(
        "Python ({}) cannot import 'tear_host'; install tear-host \
         ('pip install tear-host', 'uv add tear-host', or 'pip install tear'), \
         activate the virtual environment that has it, or run with 'uv run tear test ...'",
        py.display()
    )
}

fn resolve_python() -> CliResult<PathBuf> {
    resolve_python_with(
        std::env::var_os("TEAR_PYTHON").as_deref(),
        std::env::var_os("VIRTUAL_ENV").as_deref(),
        std::env::var_os("CONDA_PREFIX").as_deref(),
        std::env::args_os().next().as_deref(),
        std::env::current_dir().ok().as_deref(),
        std::env::var_os("PATH").as_deref(),
    )
}

/// Resolves Python without canonicalizing symlinks (PEP 405 venvs inspect `argv[0]`):
/// `TEAR_PYTHON` -> `VIRTUAL_ENV` -> direct venv `argv[0]` -> `CONDA_PREFIX` -> `PATH`.
fn resolve_python_with(
    tear_py: Option<&OsStr>,
    venv: Option<&OsStr>,
    conda: Option<&OsStr>,
    arg0: Option<&OsStr>,
    cwd: Option<&Path>,
    path: Option<&OsStr>,
) -> CliResult<PathBuf> {
    if let Some(raw) = tear_py.filter(|v| !v.is_empty()) {
        let p = Path::new(raw);
        if has_sep(raw) {
            return is_exec(p).then(|| p.to_path_buf()).ok_or_else(|| {
                CliError::new(format!(
                    "TEAR_PYTHON={} is not an executable file",
                    p.display()
                ))
            });
        }
        return find_on_path(raw, path).ok_or_else(|| {
            CliError::new(format!("TEAR_PYTHON={} not found on PATH", p.display()))
        });
    }
    let venv_bin = if cfg!(windows) { "Scripts" } else { "bin" };
    if let Some(py) = venv
        .filter(|v| !v.is_empty())
        .and_then(|v| python_in_dir(&Path::new(v).join(venv_bin)))
    {
        return Ok(py);
    }
    if let Some(invoked) = arg0.filter(|v| !v.is_empty()).and_then(|a| {
        if has_sep(a) {
            let p = Path::new(a);
            Some(if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd.map_or_else(|| p.to_path_buf(), |d| d.join(p))
            })
        } else {
            find_on_path(a, path)
        }
    }) {
        let in_venv = invoked
            .parent()
            .filter(|d| d.parent().is_some_and(|r| r.join("pyvenv.cfg").is_file()));
        if let Some(py) = in_venv.and_then(python_in_dir) {
            return Ok(py);
        }
    }
    if let Some(c) = conda.filter(|v| !v.is_empty()) {
        let dir = if cfg!(windows) {
            PathBuf::from(c)
        } else {
            Path::new(c).join("bin")
        };
        if let Some(py) = python_in_dir(&dir) {
            return Ok(py);
        }
    }
    if let Some(path) = path {
        for dir in std::env::split_paths(path).filter(|d| !d.as_os_str().is_empty()) {
            if let Some(py) = python_in_dir(&dir) {
                return Ok(py);
            }
        }
    }
    Err(CliError::new(
        "python3 not found; install Python 3.11+, activate a virtual environment, \
         or run with 'uv run tear test ...' (or set TEAR_PYTHON)",
    ))
}

fn has_sep(raw: &OsStr) -> bool {
    raw.to_string_lossy().chars().any(std::path::is_separator)
}

fn python_in_dir(dir: &Path) -> Option<PathBuf> {
    PY_NAMES.iter().map(|n| dir.join(n)).find(|p| is_exec(p))
}

fn find_on_path(name: &OsStr, path: Option<&OsStr>) -> Option<PathBuf> {
    for dir in std::env::split_paths(path?).filter(|d| !d.as_os_str().is_empty()) {
        let c = dir.join(name);
        if is_exec(&c) {
            return Some(c);
        }
        #[cfg(windows)]
        if Path::new(name).extension().is_none() {
            let exe = dir.join(format!("{}.exe", name.to_string_lossy()));
            if is_exec(&exe) {
                return Some(exe);
            }
        }
    }
    None
}

fn is_exec(path: &Path) -> bool {
    let Ok(m) = std::fs::metadata(path) else {
        return false;
    };
    if !m.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        m.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exec(p: &Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn resolve_python_covers_all_five_rows() {
        let tmp = tempfile::tempdir().unwrap();
        let (py, bin) = (PY_NAMES[0], if cfg!(windows) { "Scripts" } else { "bin" });
        let root = tmp.path();
        let (custom, venv) = (root.join("custom").join(py), root.join("venv"));
        let venv_py = venv.join(bin).join(py);
        let direct = root.join("direct");
        let (direct_exe, direct_py) = (direct.join(bin).join("tear"), direct.join(bin).join(py));
        let tool = root.join("tool");
        let (tool_real, tool_py) = (tool.join(bin).join("tear"), tool.join(bin).join(py));
        let (tbin, tshim) = (root.join("tbin"), root.join("tbin/tear"));
        let conda = root.join("conda");
        let conda_py = (if cfg!(windows) {
            conda.clone()
        } else {
            conda.join("bin")
        })
        .join(py);
        let (shims, path_py) = (root.join("shims"), root.join("shims").join(py));
        for f in [
            &custom,
            &direct_exe,
            &direct_py,
            &tool_real,
            &tool_py,
            &conda_py,
            &path_py,
        ] {
            exec(f);
        }
        std::fs::write(direct.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        std::fs::write(tool.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        #[cfg(unix)]
        {
            std::fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(&path_py, &venv_py).unwrap();
            std::fs::create_dir_all(&tbin).unwrap();
            std::os::unix::fs::symlink(&tool_real, &tshim).unwrap();
        }
        #[cfg(not(unix))]
        {
            exec(&venv_py);
            exec(&tshim);
        }
        let path = std::env::join_paths([&tbin, &shims]).unwrap();
        let rel = format!("direct/{bin}/tear");
        let (cu, ve, co, sh) = (
            custom.as_os_str(),
            venv.as_os_str(),
            conda.as_os_str(),
            tshim.as_os_str(),
        );
        let check = |tp, v, c, a0, cwd, want: &PathBuf| {
            assert_eq!(
                resolve_python_with(tp, v, c, a0, cwd, Some(&path)).unwrap(),
                *want
            );
        };
        check(Some(cu), Some(ve), None, None, None, &custom);
        check(None, Some(ve), Some(co), None, None, &venv_py);
        check(None, None, Some(co), Some(sh), None, &conda_py);
        check(None, None, None, Some(OsStr::new("tear")), None, &path_py);
        check(None, None, None, Some(sh), None, &path_py);
        check(
            None,
            None,
            None,
            Some(OsStr::new(&rel)),
            Some(root),
            &direct_py,
        );
        check(
            None,
            None,
            None,
            Some(OsStr::new("/usr/local/bin/tear")),
            None,
            &path_py,
        );
        assert!(
            resolve_python_with(None, None, None, None, None, Some(OsStr::new("")))
                .unwrap_err()
                .message
                .contains("python3 not found")
        );
    }

    #[test]
    fn display_path_errors_and_non_utf8() {
        let cwd = Some(Path::new("/work/proj"));
        for (p, want) in [
            ("/work/proj/a.tear.py", "a.tear.py"),
            (".//a.tear.py", "a.tear.py"),
            (".//-daily.tear.py", "./-daily.tear.py"),
            ("./-daily.tear.py", "./-daily.tear.py"),
            ("/work/proj/-daily.tear.py", "./-daily.tear.py"),
            ("py-alias/case.tear.py", "py-alias/case.tear.py"),
        ] {
            assert_eq!(display_python_path_in(Path::new(p), cwd), want);
        }
        let h = PythonHost {
            command: HostCommand::new("py"),
            display: "a.tear.py".into(),
            python: "/v/bin/python3".into(),
        };
        assert!(h
            .describe_error("No module named 'tear_host'".into())
            .message
            .contains("pip install tear-host"));
        assert!(h
            .describe_error("host exited with exit status: 0 before replying".into())
            .message
            .contains("serve_tests"));
        assert_eq!(format_setup_timeout(Duration::from_secs(10)), "10 seconds");
        assert_eq!(format_setup_timeout(Duration::from_millis(250)), "250 ms");
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bad = PathBuf::from(std::ffi::OsString::from_vec(b"caf\xe9.tear.py".to_vec()));
            let non_test = PathBuf::from(std::ffi::OsString::from_vec(b"caf\xe9.py".to_vec()));
            assert!(is_python_test_os_name(bad.as_os_str()));
            assert!(!is_python_test_os_name(non_test.as_os_str()));
            assert!(PythonHost::load(&bad, None)
                .unwrap_err()
                .message
                .contains("UTF-8"));
        }
    }
}
