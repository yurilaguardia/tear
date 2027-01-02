//! What `tear test` runs: test files (*.tear.ts, *.tear.py, or any explicit .py), systems and
//! components (*.system.ts, *.tear.tsx), folders, Rust crates that depend on `tear-host`, and
//! host commands given with --host.

use crate::output::{with_stack, CliResult};
use crate::python_host::{is_python_env_dir, is_python_test_name, is_python_test_os_name};
use crate::rust_host::{is_crate_target, CrateHost};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use tear_mbt_core::test::TestInfo;
use tear_mbt_core::{HostAdapter, Need, Reply};
use tear_run::host_link::LinkHost;
use tear_run::HostLink;

/// One thing `tear test` runs.
#[derive(Clone, Debug)]
pub enum Target {
    /// A `*.tear.ts` file, served by `bun @tear/mbt/cli host <file> <id>`.
    TestFile(PathBuf),
    /// A `*.system.ts` system or a `*.tear.tsx` component: hosts plus a driver process.
    System(PathBuf),
    /// A Rust crate whose binary serves tests through `tear-host`.
    Crate(PathBuf),
    /// A Python test file (`*.tear.py`, or any explicit `.py` file).
    Python { path: PathBuf, explicit: bool },
    /// Any host command (`--host '<cmd>'`).
    HostCommand(String),
}

impl Target {
    pub fn is_system(&self) -> bool {
        matches!(self, Self::System(_))
    }
}

/// The targets and test-id filters a command line names.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    pub targets: Vec<Target>,
    pub tests: Vec<String>,
}

/// Splits positionals into targets and test ids: a positional that exists on disk or ends in
/// `.ts`, `.tsx`, `.jsx`, `.py` or `Cargo.toml` is a target, anything else filters test ids.
pub fn split_args(positionals: &[String]) -> CliResult<Selection> {
    let mut out = Selection::default();
    let mut from_folder = Vec::new();
    for arg in positionals {
        if !names_a_target(arg) {
            out.tests.push(arg.clone());
            continue;
        }
        let path = Path::new(arg);
        if path.is_dir() && !is_crate_target(path) {
            for target in folder_targets(path)? {
                push_target(&mut out.targets, &mut from_folder, target, true);
            }
        } else {
            push_target(&mut out.targets, &mut from_folder, target_of(path)?, false);
        }
    }
    Ok(out)
}

fn push_target(
    list: &mut Vec<Target>,
    from_folder: &mut Vec<bool>,
    target: Target,
    is_folder: bool,
) {
    let key = target_canon_key(&target);
    if let Some(i) = list.iter().enumerate().find_map(|(i, t)| {
        ((from_folder[i] || is_folder) && target_canon_key(t) == key).then_some(i)
    }) {
        if !is_folder {
            list[i] = target;
            from_folder[i] = false;
        }
        return;
    }
    list.push(target);
    from_folder.push(is_folder);
}

fn target_canon_key(target: &Target) -> Option<PathBuf> {
    let p = match target {
        Target::TestFile(p)
        | Target::System(p)
        | Target::Crate(p)
        | Target::Python { path: p, .. } => p,
        Target::HostCommand(_) => return None,
    };
    Some(fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
}

fn names_a_target(arg: &str) -> bool {
    let p = Path::new(arg);
    p.exists()
        || arg.ends_with(".ts")
        || arg.ends_with(".tsx")
        || arg.ends_with(".jsx")
        || arg.ends_with(".py")
        || arg.ends_with("Cargo.toml")
}

fn folder_targets(path: &Path) -> CliResult<Vec<Target>> {
    let mut found = Vec::new();
    find_files(path, 4, &mut found);
    find_python_files(path, 4, &mut found);
    find_crates(path, 4, &mut found, &mut HashSet::new());
    if found.is_empty() {
        return Err(crate::output::CliError::new(format!(
            "{}: no tests found (expected *.tear.ts, *.tear.py, *.system.ts, *.tear.tsx files or a Rust crate depending on tear-host)",
            path.display()
        )));
    }
    Ok(found)
}

fn target_of(path: &Path) -> CliResult<Target> {
    if path.is_dir() {
        if is_crate_target(path) {
            return Ok(Target::Crate(path.join("Cargo.toml")));
        }
        return Err(crate::output::CliError::new(format!(
            "{}: not a test, a system or a Rust crate (it has no Cargo.toml depending on tear-host)",
            path.display()
        )));
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if name == "Cargo.toml" {
        return Ok(Target::Crate(path.to_path_buf()));
    }
    if name.ends_with(".system.ts") || name.ends_with(".tear.tsx") || name.ends_with(".tear.jsx") {
        return Ok(Target::System(path.to_path_buf()));
    }
    if name.ends_with(".tear.ts") {
        return Ok(Target::TestFile(path.to_path_buf()));
    }
    if name.ends_with(".py") {
        return Ok(Target::Python {
            path: path.to_path_buf(),
            explicit: true,
        });
    }
    Err(crate::output::CliError::new(format!(
        "{}: not a test file; tear test runs *.tear.ts, *.tear.py (or any .py file), *.system.ts, *.tear.tsx files, folders and Rust crates",
        path.display()
    )))
}

/// The targets found under the current directory and the repository's `examples/`.
pub fn discover() -> CliResult<Vec<Target>> {
    let cwd = std::env::current_dir().map_err(crate::output::err)?;
    let root = cwd
        .ancestors()
        .find(|d| d.join(".git").exists())
        .unwrap_or(&cwd);
    let mut found = Vec::new();
    find_files(&cwd, 4, &mut found);
    find_python_files(&cwd, 4, &mut found);
    let examples = root.join("examples");
    if examples.is_dir() && !cwd.starts_with(&examples) {
        find_files(&examples, 4, &mut found);
        find_python_files(&examples, 4, &mut found);
    }
    let local = cwd.join("Cargo.toml");
    if local.is_file()
        && is_crate_target(&cwd)
        && !found.iter().any(|t| *t == Target::Crate(local.clone()))
    {
        found.push(Target::Crate(local));
    }
    if examples.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(&examples)
            .map_err(crate::output::err)?
            .filter_map(Result::ok)
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if matches!(entry.file_name().to_str(), Some("alpha" | "fixtures")) {
                continue;
            }
            let dir = entry.path();
            if dir.is_dir() && is_crate_target(&dir) {
                let target = Target::Crate(dir.join("Cargo.toml"));
                if !found.contains(&target) {
                    found.push(target);
                }
            }
        }
    }
    Ok(found)
}

fn skipped_dir(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "node_modules" | "target" | "fixtures" | "alpha")
}

fn find_files(dir: &Path, depth: usize, out: &mut Vec<Target>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        if path.is_dir() {
            if depth > 0 && !skipped_dir(&e.file_name().to_string_lossy()) {
                find_files(&path, depth - 1, out);
            }
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        let target = if name.ends_with(".system.ts")
            || name.ends_with(".tear.tsx")
            || name.ends_with(".tear.jsx")
        {
            Target::System(path)
        } else if name.ends_with(".tear.ts") {
            Target::TestFile(path)
        } else {
            continue;
        };
        if !out.contains(&target) {
            out.push(target);
        }
    }
}

fn find_python_files(dir: &Path, depth: usize, out: &mut Vec<Target>) {
    if is_python_env_dir(dir) {
        return;
    }
    for e in sorted_entries(dir) {
        let (path, raw_name) = (e.path(), e.file_name());
        if path.is_dir() {
            let name = raw_name.to_string_lossy();
            let skip = skipped_dir(&name)
                || matches!(name.as_ref(), "__pycache__" | "venv")
                || name.ends_with(".egg-info")
                || is_python_env_dir(&path);
            if depth > 0 && !skip {
                find_python_files(&path, depth - 1, out);
            }
            continue;
        }
        if !is_python_test_os_name(&raw_name) {
            continue;
        }
        if raw_name.to_str().is_some()
            && !fs::canonicalize(&path)
                .ok()
                .and_then(|p| p.file_name()?.to_str().map(is_python_test_name))
                .unwrap_or(false)
        {
            continue;
        }
        let target = Target::Python {
            path,
            explicit: false,
        };
        if !out.contains(&target) {
            out.push(target);
        }
    }
}

fn find_crates(dir: &Path, depth: usize, out: &mut Vec<Target>, seen: &mut HashSet<PathBuf>) {
    if fs::canonicalize(dir).is_ok_and(|c| !seen.insert(c)) {
        return;
    }
    for e in sorted_entries(dir) {
        let path = e.path();
        if path.is_dir() {
            if depth > 0 && !skipped_dir(&e.file_name().to_string_lossy()) {
                find_crates(&path, depth - 1, out, seen);
            }
        } else if e.file_name() == "Cargo.toml"
            && is_crate_target(&path)
            && fs::read_to_string(&path).is_ok_and(|r| r.lines().any(|l| l.trim() == "[package]"))
        {
            let target = Target::Crate(path);
            if !out.contains(&target) {
                out.push(target);
            }
        }
    }
}

fn sorted_entries(dir: &Path) -> Vec<fs::DirEntry> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect();
    entries.sort_by_key(|e| e.file_name());
    entries
}

/// Whether `path` names a system or a component test.
pub fn is_system_file(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        n.ends_with(".system.ts") || n.ends_with(".tear.tsx") || n.ends_with(".tear.jsx")
    })
}

impl PartialEq for Target {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::TestFile(a), Self::TestFile(b))
            | (Self::System(a), Self::System(b))
            | (Self::Crate(a), Self::Crate(b))
            | (Self::Python { path: a, .. }, Self::Python { path: b, .. }) => a == b,
            (Self::HostCommand(a), Self::HostCommand(b)) => a == b,
            _ => false,
        }
    }
}

/// Splits a host command into words: single quotes are literal; on Unix, double quotes honour
/// `\"` and `\\` and a backslash outside quotes escapes the next character; on Windows,
/// backslashes outside quotes are literal and inside double quotes `\` only escapes `"`.
pub fn split_shell_words(cmd: &str) -> CliResult<Vec<String>> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut has_word = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' | '\n' => {
                if has_word {
                    words.push(std::mem::take(&mut word));
                    has_word = false;
                }
            }
            '\'' => {
                has_word = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(ch) => word.push(ch),
                        None => {
                            return Err(crate::output::CliError::new(
                                "--host: unterminated single quote",
                            ))
                        }
                    }
                }
            }
            '"' => {
                has_word = true;
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            #[cfg(not(windows))]
                            Some(ch @ ('"' | '\\')) => word.push(ch),
                            #[cfg(windows)]
                            Some('"') => word.push('"'),
                            Some(ch) => {
                                word.push('\\');
                                word.push(ch);
                            }
                            None => {
                                return Err(crate::output::CliError::new(
                                    "--host: unterminated double quote",
                                ))
                            }
                        },
                        Some(ch) => word.push(ch),
                        None => {
                            return Err(crate::output::CliError::new(
                                "--host: unterminated double quote",
                            ))
                        }
                    }
                }
            }
            #[cfg(not(windows))]
            '\\' => {
                has_word = true;
                match chars.next() {
                    Some(ch) => word.push(ch),
                    None => {
                        return Err(crate::output::CliError::new(
                            "--host: a trailing backslash escapes nothing",
                        ))
                    }
                }
            }
            ch => {
                has_word = true;
                word.push(ch);
            }
        }
    }
    if has_word {
        words.push(word);
    }
    if words.is_empty() {
        return Err(crate::output::CliError::new("--host needs a command"));
    }
    Ok(words)
}

/// A `--host` command: its program and arguments.
pub fn host_command(cmd: &str) -> CliResult<tear_run::HostCommand> {
    let mut words = split_shell_words(cmd)?;
    let program = words.remove(0);
    let mut command = tear_run::HostCommand::new(program);
    for w in words {
        command = command.arg(w);
    }
    Ok(command)
}

/// A crate target, loaded: its manifest and binary.
pub fn crate_host(path: &Path) -> CliResult<CrateHost> {
    CrateHost::load(path)
}

/// Lists a host's tests (the `describe` need, before any trial). An error keeps the host's stack.
pub(crate) fn describe<L: HostLink>(host: &mut LinkHost<L>) -> Result<Vec<TestInfo>, String> {
    match host.answer(Need::Describe) {
        Reply::Described(Ok(tests)) => Ok(tests),
        Reply::Described(Err(e)) => Err(with_stack(&e.message, e.stack.as_deref())),
        _ => Err("the host answered describe with the wrong reply".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_are_paths_and_anything_else_filters_test_ids() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.tear.ts");
        std::fs::write(&file, "").unwrap();
        let s = split_args(&[
            file.to_string_lossy().into_owned(),
            "b.system.ts".to_owned(),
            "Cargo.toml".to_owned(),
            "adds".to_owned(),
            "12".to_owned(),
        ])
        .unwrap();
        assert!(matches!(s.targets[0], Target::TestFile(_)));
        assert!(matches!(s.targets[1], Target::System(_)));
        assert!(matches!(s.targets[2], Target::Crate(_)));
        assert_eq!(s.tests, ["adds", "12"]);
    }

    #[test]
    fn only_test_and_system_suffixes_are_targets() {
        assert!(is_system_file(Path::new("a.system.ts")));
        assert!(is_system_file(Path::new("a.tear.tsx")));
        assert!(split_args(&["a.app.ts".to_owned()]).is_err());
    }

    #[test]
    fn python_files_and_folders_discover_safely() {
        let s = split_args(&["app.tear.py".into(), "custom.py".into()]).unwrap();
        assert_eq!(
            s.targets,
            [
                Target::Python {
                    path: "app.tear.py".into(),
                    explicit: true
                },
                Target::Python {
                    path: "custom.py".into(),
                    explicit: true
                },
            ]
        );
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let put = |rel: &str, body: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        };
        for (rel, body) in [
            ("a.tear.py", ""),
            ("b.tear.ts", ""),
            ("venv/ts_kept.tear.ts", ""),
            (
                "rust_ok/Cargo.toml",
                "[package]\nname=\"x\"\n[dependencies]\ntear-host=\"0.1\"\n",
            ),
            (
                "ws/Cargo.toml",
                "[workspace]\n[workspace.dependencies]\ntear-host=\"0.1\"\n",
            ),
            ("helper.py", ""),
            ("test_tear.py", ""),
            (".hidden.tear.py", ""),
            ("venv/skip.tear.py", ""),
            ("custom_env/pyvenv.cfg", "home = /usr/bin\n"),
            ("custom_env/skip.tear.py", ""),
            ("conda_env/conda-meta/keep", ""),
            ("conda_env/skip.tear.py", ""),
            ("__pycache__/skip.tear.py", ""),
            ("demo.egg-info/skip.tear.py", ""),
        ] {
            put(rel, body);
        }
        let found = split_args(&[root.to_string_lossy().into_owned()]).unwrap();
        assert_eq!(
            found.targets,
            [
                Target::TestFile(root.join("b.tear.ts")),
                Target::TestFile(root.join("venv/ts_kept.tear.ts")),
                Target::Python {
                    path: root.join("a.tear.py"),
                    explicit: false
                },
                Target::Crate(root.join("rust_ok/Cargo.toml")),
            ]
        );
        put("rust_ok/extra.tear.ts", "");
        put("rust_ok/extra.tear.py", "");
        let krate = split_args(&[root.join("rust_ok").to_string_lossy().into_owned()]).unwrap();
        assert_eq!(
            krate.targets,
            [Target::Crate(root.join("rust_ok/Cargo.toml"))]
        );
        assert!(split_args(&[tempfile::tempdir()
            .unwrap()
            .path()
            .to_string_lossy()
            .into_owned()])
        .is_err());
    }

    #[test]
    fn host_commands_split_like_a_shell() {
        assert_eq!(
            split_shell_words("bun run host.ts --flag 'a b'").unwrap(),
            ["bun", "run", "host.ts", "--flag", "a b"]
        );
        assert_eq!(
            split_shell_words(r#"sh -c "echo \"hi\" ""#).unwrap(),
            ["sh", "-c", "echo \"hi\" "]
        );
        #[cfg(not(windows))]
        assert_eq!(split_shell_words(r"a\ b c").unwrap(), ["a b", "c"]);
        assert!(split_shell_words("'open").is_err());
        assert!(split_shell_words("   ").is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_host_commands_keep_backslashes_literal() {
        assert_eq!(
            split_shell_words(r"C:\work\app\target\debug\my_host.exe").unwrap(),
            [r"C:\work\app\target\debug\my_host.exe"]
        );
        assert_eq!(
            split_shell_words(r"node -e 'console.log(process.argv[1])' C:\work\app\host.ts")
                .unwrap(),
            [
                "node",
                "-e",
                "console.log(process.argv[1])",
                r"C:\work\app\host.ts",
            ]
        );
        assert_eq!(
            split_shell_words(r"node 'C:\work\app\host.ts'").unwrap(),
            ["node", r"C:\work\app\host.ts"]
        );
        assert_eq!(
            split_shell_words(r"C:\work\app\host.exe --dir C:\work\data\").unwrap(),
            [r"C:\work\app\host.exe", "--dir", r"C:\work\data\"]
        );
        assert_eq!(
            split_shell_words(r"\\server\share\host.exe").unwrap(),
            [r"\\server\share\host.exe"]
        );
        assert_eq!(
            split_shell_words(r#""\\server\share\my host.exe" --flag"#).unwrap(),
            [r"\\server\share\my host.exe", "--flag"]
        );
        assert_eq!(
            split_shell_words(r#""C:\Program Files\My App\host.exe" --dir "C:\My Data\run""#)
                .unwrap(),
            [
                r"C:\Program Files\My App\host.exe",
                "--dir",
                r"C:\My Data\run"
            ]
        );
        assert_eq!(
            split_shell_words(r#"sh -c "echo \"hi\" C:\work\app""#).unwrap(),
            ["sh", "-c", r#"echo "hi" C:\work\app"#]
        );
        assert_eq!(
            split_shell_words(r"C:\work\a\ b").unwrap(),
            [r"C:\work\a\", "b"]
        );
        assert!(split_shell_words(r#""unterminated\""#).is_err());
        assert!(split_shell_words(r#""unterminated\"#).is_err());
    }
}
