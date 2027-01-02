#![cfg(unix)]
//! Python whole-app tests run directly by `tear test`: single `.py` files, folder discovery,
//! mixed-language folders, replay quoting, virtual environments, and actionable errors.

mod support;

use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use support::{fixtures, json, printed_replay, repo_root, said, target_dir, tear_bin, Project};

const PY_COUNTER: &str = r#"from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests


class CounterHost(Host):
    def open(self, ctx: HostCtx):
        return {"n": 0, "bug": ctx.bug == "skip"}

    def act(self, app, action, ctx: HostCtx):
        if action["kind"] == "inc":
            app["n"] += 2 if (app["bug"] and app["n"] == 2) else 1
        elif action["kind"] == "dec":
            app["n"] -= 1
        return app["n"]

    def observe(self, app, ctx: HostCtx):
        return {"n": app["n"]}


class CounterTest(Test):
    def info(self) -> TestInfo:
        return TestInfo(
            id="py-counter",
            description="a Python counter whose planted bug skips a count",
            max_steps=6,
            bug="skip",
            hosts=["counter"],
        )

    def hosts(self):
        return {"counter": CounterHost()}

    def state(self):
        return 0

    def choices(self, w: World):
        choices = [Choice.exact({"kind": "inc"})]
        if w.state > 0:
            choices.append(Choice.exact({"kind": "dec"}))
        return choices

    def act(self, w: World, action):
        if action["kind"] == "inc":
            w.state += 1
        elif action["kind"] == "dec":
            w.state -= 1
        w.send("counter", action)

    def check(self, w: World):
        snap = w.snapshot("counter")
        expect_eq("count-agrees", w.state, snap["n"])


if __name__ == "__main__":
    serve_tests(CounterTest())
"#;

const PY_MULTI_TEST: &str = r#"from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests


class BoxHost(Host):
    def open(self, ctx: HostCtx):
        return {"v": 0}

    def act(self, app, action, ctx: HostCtx):
        app["v"] += 1
        return app["v"]

    def observe(self, app, ctx: HostCtx):
        return {"v": app["v"]}


class NamedTest(Test):
    def __init__(self, test_id: str) -> None:
        self._id = test_id

    def info(self) -> TestInfo:
        return TestInfo(id=self._id, max_steps=4, hosts=["box"])

    def hosts(self):
        return {"box": BoxHost()}

    def state(self):
        return 0

    def choices(self, w: World):
        return [Choice.exact({"kind": "step"})]

    def act(self, w: World, action):
        w.state += 1
        w.send("box", action)

    def check(self, w: World):
        expect_eq("box-agrees", w.state, w.snapshot("box")["v"])


if __name__ == "__main__":
    serve_tests([NamedTest("alpha"), NamedTest("beta")])
"#;

fn python_host_src() -> PathBuf {
    repo_root().join("hosts/python/src")
}

fn tear_py(cwd: &Path, args: &[&str]) -> Output {
    Command::new(tear_bin())
        .arg("--json")
        .args(args)
        .current_dir(cwd)
        .env("PYTHONPATH", python_host_src())
        .env_remove("TEAR_PYTHON")
        .env_remove("VIRTUAL_ENV")
        .output()
        .unwrap()
}

fn tear_py_human(cwd: &Path, args: &[&str]) -> Output {
    Command::new(tear_bin())
        .args(args)
        .current_dir(cwd)
        .env("PYTHONPATH", python_host_src())
        .env_remove("TEAR_PYTHON")
        .env_remove("VIRTUAL_ENV")
        .output()
        .unwrap()
}

fn replay_line(human: &str) -> String {
    human
        .lines()
        .find_map(|line| line.trim().strip_prefix("replay:"))
        .unwrap_or_else(|| panic!("no replay line in:\n{human}"))
        .trim()
        .to_owned()
}

fn run_shell_replay(cwd: &Path, cmd_line: &str) -> Output {
    let bin_dir = tear_bin().parent().unwrap().to_path_buf();
    let existing_path = std::env::var_os("PATH").unwrap_or_default();
    let mut paths = vec![bin_dir];
    paths.extend(std::env::split_paths(&existing_path));
    let joined_path = std::env::join_paths(paths).unwrap();
    Command::new("sh")
        .args(["-c", cmd_line])
        .current_dir(cwd)
        .env("PATH", joined_path)
        .env("PYTHONPATH", python_host_src())
        .env_remove("TEAR_PYTHON")
        .env_remove("VIRTUAL_ENV")
        .output()
        .unwrap()
}

fn create_venv_without_pip(venv_dir: &Path) -> PathBuf {
    let out = Command::new("python3")
        .args(["-m", "venv", "--without-pip"])
        .arg(venv_dir)
        .output()
        .expect("run python3 -m venv");
    assert!(out.status.success(), "creating venv failed: {}", said(&out));
    let site_out = Command::new(venv_dir.join("bin/python3"))
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib'))",
        ])
        .output()
        .expect("query venv site-packages");
    assert!(
        site_out.status.success(),
        "querying site-packages failed: {}",
        said(&site_out)
    );
    PathBuf::from(String::from_utf8_lossy(&site_out.stdout).trim())
}

fn top_level_keys(v: &Value) -> BTreeSet<String> {
    v.as_object()
        .expect("JSON report object")
        .keys()
        .cloned()
        .collect()
}

#[test]
fn python_file_runs_directly_passes_fixed_catches_and_shrinks_bug_and_matches_ts_json_shape() {
    let project = Project::new();
    project.install("counter.tear.py", PY_COUNTER);
    project.install("my_test.py", PY_COUNTER);
    project.install("counter.tear.ts", fixtures::COUNTER);

    let fixed = json(
        &tear_py(
            project.path(),
            &["test", "counter.tear.py", "--fixed", "--runs", "20"],
        ),
        0,
    );
    assert_eq!(fixed["status"], "pass", "{fixed}");
    assert_eq!(fixed["verdict"], "pass", "{fixed}");
    assert_eq!(fixed["testId"], "py-counter", "{fixed}");
    assert_eq!(fixed["target"], "counter.tear.py", "{fixed}");
    assert_eq!(fixed["passed"], 20, "{fixed}");

    let py_bug = json(
        &tear_py(
            project.path(),
            &[
                "test",
                "counter.tear.py",
                "--plant-bug",
                "--runs",
                "40",
                "--seed",
                "1",
            ],
        ),
        1,
    );
    assert_eq!(py_bug["status"], "fail", "{py_bug}");
    assert_eq!(py_bug["verdict"], "fail", "{py_bug}");
    assert_eq!(py_bug["target"], "counter.tear.py", "{py_bug}");
    assert_eq!(
        py_bug["failure"]["origin"]["operator"], "assert:count-agrees",
        "{py_bug}"
    );
    let steps = py_bug["failure"]["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 3, "bug should shrink to 3 inc steps: {py_bug}");
    assert!(
        py_bug["failure"]["replayToken"]
            .as_str()
            .is_some_and(|t| t.starts_with("tpbt1_")),
        "{py_bug}"
    );

    let ts_bug = json(
        &project.tear(&[
            "test",
            "counter.tear.ts",
            "--plant-bug",
            "--runs",
            "40",
            "--seed",
            "1",
        ]),
        1,
    );
    assert_eq!(
        top_level_keys(&py_bug),
        top_level_keys(&ts_bug),
        "Python --json report shape should match *.tear.ts\npy: {py_bug}\nts: {ts_bug}"
    );

    // Any explicit .py file works directly, not only *.tear.py.
    let arbitrary_fixed = json(
        &tear_py(
            project.path(),
            &["test", "my_test.py", "--fixed", "--runs", "10"],
        ),
        0,
    );
    assert_eq!(arbitrary_fixed["status"], "pass", "{arbitrary_fixed}");
    assert_eq!(arbitrary_fixed["target"], "my_test.py", "{arbitrary_fixed}");

    let arbitrary_bug = json(
        &tear_py(
            project.path(),
            &[
                "test",
                "my_test.py",
                "--plant-bug",
                "--runs",
                "40",
                "--seed",
                "1",
            ],
        ),
        1,
    );
    assert_eq!(arbitrary_bug["status"], "fail", "{arbitrary_bug}");
    assert_eq!(
        arbitrary_bug["failure"]["origin"]["operator"], "assert:count-agrees",
        "{arbitrary_bug}"
    );
}

#[test]
fn printed_replay_command_works_with_spaces_from_file_and_folder_and_supports_twice() {
    let project = Project::new();
    project.install("my py tests/counter.tear.py", PY_COUNTER);

    for (label, target) in [
        ("file", "my py tests/counter.tear.py"),
        ("folder", "my py tests"),
    ] {
        let human = tear_py_human(
            project.path(),
            &["test", target, "--plant-bug", "--runs", "40", "--seed", "1"],
        );
        assert_eq!(human.status.code(), Some(1), "{label}: {}", said(&human));
        let text = said(&human);
        let cmd = replay_line(&text);
        assert!(
            cmd.contains("'my py tests/counter.tear.py'"),
            "{label}: replay line should quote path with spaces: {cmd}"
        );

        let replayed_sh = run_shell_replay(project.path(), &cmd);
        assert_eq!(
            replayed_sh.status.code(),
            Some(1),
            "{label}: shell replay failed: {}",
            said(&replayed_sh)
        );
        assert!(
            said(&replayed_sh).contains("reproduced the failure"),
            "{label}: {}",
            said(&replayed_sh)
        );

        let mut args = vec!["test".to_owned()];
        args.extend(printed_replay(&text));
        args.push("--twice".to_owned());
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let twice = json(&tear_py(project.path(), &arg_refs), 1);
        assert_eq!(twice["reproducedFailure"], true, "{label}: {twice}");
        assert_eq!(twice["identical"], true, "{label}: {twice}");
        assert_eq!(
            twice["target"], "my py tests/counter.tear.py",
            "{label}: JSON target should stay unquoted: {twice}"
        );
    }
}

#[test]
fn multi_test_python_file_filters_with_test_flag_and_runs_in_parallel_with_jobs() {
    let project = Project::new();
    project.install("suite.tear.py", PY_MULTI_TEST);

    for id in ["alpha", "beta"] {
        let one = json(
            &tear_py(
                project.path(),
                &["test", "suite.tear.py", "--test", id, "--runs", "5"],
            ),
            0,
        );
        assert_eq!(one["status"], "pass", "{one}");
        assert_eq!(one["testId"], id, "{one}");
    }

    let both = json(
        &tear_py(
            project.path(),
            &["test", "suite.tear.py", "--jobs", "2", "--runs", "5"],
        ),
        0,
    );
    assert_eq!(both["status"], "pass", "{both}");
    let tests: Vec<&str> = both["tests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["test"].as_str().unwrap())
        .collect();
    assert_eq!(tests, vec!["alpha", "beta"], "{both}");
}

#[test]
fn folder_target_runs_tear_py_and_skips_ordinary_pytest_and_venv_files() {
    let project = Project::new();
    let sentinel = project.path().join("sentinel.txt");
    let bomb = format!(
        "from pathlib import Path\nPath({:?}).write_text('ran')\nraise SystemExit(99)\n",
        sentinel.to_string_lossy()
    );

    project.install("suite/counter.tear.py", PY_COUNTER);
    project.install(
        "suite/nested/more.tear.py",
        &PY_COUNTER.replace("py-counter", "py-nested"),
    );

    // Must never be executed during folder discovery.
    project.install("suite/.hidden.tear.py", &bomb);
    project.install("suite/helper.py", &bomb);
    project.install("suite/test_app.py", &bomb);
    project.install("suite/app_test.py", &bomb);
    project.install("suite/test_tear.py", &bomb);
    project.install("suite/.venv/lib/bad.tear.py", &bomb);
    project.install("suite/venv/lib/bad.tear.py", &bomb);
    project.install("suite/custom_env/pyvenv.cfg", "home = /usr/bin\n");
    project.install("suite/custom_env/bad.tear.py", &bomb);
    std::fs::create_dir_all(project.path().join("suite/conda_env/conda-meta")).unwrap();
    project.install("suite/conda_env/bad.tear.py", &bomb);
    project.install("suite/__pycache__/bad.tear.py", &bomb);
    project.install("suite/pkg.egg-info/bad.tear.py", &bomb);

    let rep = json(
        &tear_py(project.path(), &["test", "suite", "--runs", "5"]),
        0,
    );
    assert_eq!(rep["status"], "pass", "{rep}");
    let tests: Vec<&str> = rep["tests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["test"].as_str().unwrap())
        .collect();
    assert_eq!(tests, vec!["py-counter", "py-nested"], "{rep}");
    assert!(
        !sentinel.exists(),
        "a non-tear or venv Python file was executed"
    );
}

#[test]
fn empty_or_non_test_folder_fails_with_exit_3() {
    let project = Project::new();
    std::fs::create_dir_all(project.path().join("empty_dir")).unwrap();
    project.install("non_test_dir/helper.py", "x = 1\n");
    project.install("non_test_dir/test_foo.py", "def test_x(): assert True\n");

    for dir in ["empty_dir", "non_test_dir"] {
        let out = tear_py(project.path(), &["test", dir]);
        assert_eq!(out.status.code(), Some(3), "{dir}: {}", said(&out));
        let text = said(&out);
        assert!(
            text.contains(dir) && text.contains("no tests"),
            "{dir}: unexpected error: {text}"
        );
    }
}

#[test]
fn mixed_language_folder_runs_typescript_rust_and_python_together() {
    let project = Project::new();
    let crates = repo_root().join("crates");
    project.install("mixed/counter.tear.ts", fixtures::COUNTER);
    project.install("mixed/counter.tear.py", PY_COUNTER);
    project.write(
        "mixed/rust-host/Cargo.toml",
        &format!(
            "[package]\nname = \"tear-cli-mixed-host\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             publish = false\n\n[workspace]\n\n[dependencies]\nserde_json = \"1\"\n\
             tear-protocol = {{ path = {:?} }}\n\
             tear-host = {{ path = {:?}, optional = true }}\n",
            crates.join("tear-protocol"),
            crates.join("tear-host"),
        ),
    );
    project.copy(
        "mixed/rust-host/Cargo.lock",
        &support::fixture("rust-host/Cargo.lock"),
    );
    project.copy(
        "mixed/rust-host/src/main.rs",
        &support::fixture("rust-host/src/main.rs"),
    );

    let shared_target = target_dir()
        .parent()
        .unwrap()
        .join("tear-cli-mixed-rust-host");
    let out = Command::new(tear_bin())
        .args(["--json", "test", "mixed", "--runs", "5"])
        .current_dir(project.path())
        .env("PYTHONPATH", python_host_src())
        .env("CARGO_TARGET_DIR", &shared_target)
        .env_remove("TEAR_PYTHON")
        .env_remove("VIRTUAL_ENV")
        .output()
        .unwrap();
    let rep = json(&out, 0);
    assert_eq!(rep["status"], "pass", "{rep}");
    let tests: BTreeSet<&str> = rep["tests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["test"].as_str().unwrap())
        .collect();
    assert_eq!(
        tests,
        BTreeSet::from(["counter-ts", "py-counter", "rust-counter"]),
        "{rep}"
    );
}

#[test]
fn bare_tear_test_discovers_tear_py_in_cwd() {
    let project = Project::new();
    let sentinel = project.path().join("sentinel.txt");
    project.install("counter.tear.py", PY_COUNTER);
    project.install(
        "helper.py",
        &format!(
            "from pathlib import Path\nPath({:?}).write_text('ran')\n",
            sentinel.to_string_lossy()
        ),
    );

    let rep = json(&tear_py(project.path(), &["test", "--runs", "5"]), 0);
    assert_eq!(rep["status"], "pass", "{rep}");
    assert_eq!(rep["testId"], "py-counter", "{rep}");
    assert!(!sentinel.exists(), "helper.py should not be executed");
}

#[test]
fn active_virtual_env_is_preferred_preserving_symlink_and_uv_run_works() {
    let project = Project::new();
    let venv_tmp = tempfile::tempdir().unwrap();
    let venv_dir = venv_tmp.path().join("my-venv");
    let site_packages = create_venv_without_pip(&venv_dir);
    std::fs::write(
        site_packages.join("tear_host_dev.pth"),
        format!("{}\n", python_host_src().display()),
    )
    .unwrap();

    // Proves VIRTUAL_ENV's interpreter was selected, its symlink argv[0] was NOT canonicalized
    // (PEP 405 sets sys.prefix to the venv only when invoked via the venv's symlink path),
    // and tear_host loaded from the venv's site-packages without PYTHONPATH.
    let venv_test = r#"import os
import sys
from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests


class VenvHost(Host):
    def open(self, ctx: HostCtx):
        return {"prefix": os.path.realpath(sys.prefix)}

    def act(self, app, action, ctx: HostCtx):
        return app["prefix"]

    def observe(self, app, ctx: HostCtx):
        return app


class VenvTest(Test):
    def info(self) -> TestInfo:
        return TestInfo(id="venv-check", max_steps=2, hosts=["env"])

    def hosts(self):
        return {"env": VenvHost()}

    def choices(self, w: World):
        return [Choice.exact("check")]

    def act(self, w: World, action):
        w.send("env", action)

    def check(self, w: World):
        expected = os.path.realpath(os.environ["EXPECTED_VENV"])
        expect_eq("venv-prefix", expected, w.snapshot("env")["prefix"])


if __name__ == "__main__":
    serve_tests(VenvTest())
"#;
    project.install("venv_check.tear.py", venv_test);

    // 1. Direct VIRTUAL_ENV activation (no PYTHONPATH).
    let out = Command::new(tear_bin())
        .args(["--json", "test", "venv_check.tear.py", "--runs", "3"])
        .current_dir(project.path())
        .env("VIRTUAL_ENV", &venv_dir)
        .env("EXPECTED_VENV", &venv_dir)
        .env_remove("PYTHONPATH")
        .env_remove("TEAR_PYTHON")
        .output()
        .unwrap();
    let rep = json(&out, 0);
    assert_eq!(rep["status"], "pass", "{rep}");
    assert_eq!(rep["testId"], "venv-check", "{rep}");

    // 2. `uv run --no-project --python <venv>/bin/python3 tear test ...` if `uv` is installed.
    let uv_available = Command::new("uv")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if uv_available {
        let uv_out = Command::new("uv")
            .args(["run", "--no-project", "--python"])
            .arg(venv_dir.join("bin/python3"))
            .arg(tear_bin())
            .args(["--json", "test", "venv_check.tear.py", "--runs", "3"])
            .current_dir(project.path())
            .env("EXPECTED_VENV", &venv_dir)
            .env_remove("VIRTUAL_ENV")
            .env_remove("PYTHONPATH")
            .env_remove("TEAR_PYTHON")
            .output()
            .unwrap();
        let uv_rep = json(&uv_out, 0);
        assert_eq!(uv_rep["status"], "pass", "{uv_rep}");
        assert_eq!(uv_rep["testId"], "venv-check", "{uv_rep}");
    }
}

#[test]
fn missing_python_fails_with_exit_3_and_actionable_message() {
    let project = Project::new();
    project.install("counter.tear.py", PY_COUNTER);

    let out = Command::new(tear_bin())
        .args(["test", "counter.tear.py"])
        .current_dir(project.path())
        .env("PATH", "")
        .env_remove("VIRTUAL_ENV")
        .env_remove("TEAR_PYTHON")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3), "{}", said(&out));
    let text = said(&out);
    assert!(
        text.contains("python3 not found")
            && text.contains("TEAR_PYTHON")
            && text.contains("uv run tear test"),
        "unexpected missing-python error: {text}"
    );
}

#[test]
fn missing_tear_host_fails_with_exit_3_and_actionable_message() {
    let project = Project::new();
    project.install("counter.tear.py", PY_COUNTER);

    // Use an isolated empty venv so this test fails reliably even if system python has tear_host.
    let venv_tmp = tempfile::tempdir().unwrap();
    let empty_venv = venv_tmp.path().join("empty-venv");
    let _ = create_venv_without_pip(&empty_venv);

    let out = Command::new(tear_bin())
        .args(["test", "counter.tear.py"])
        .current_dir(project.path())
        .env("VIRTUAL_ENV", &empty_venv)
        .env_remove("PYTHONPATH")
        .env_remove("TEAR_PYTHON")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3), "{}", said(&out));
    let text = said(&out);
    assert!(
        text.contains("counter.tear.py")
            && text.contains("tear_host")
            && (text.contains("pip install tear-host") || text.contains("uv add tear-host"))
            && text.contains("uv run tear test"),
        "unexpected missing-tear_host error: {text}"
    );
}

#[test]
fn host_flag_with_python3_still_works() {
    let project = Project::new();
    project.install("counter.tear.py", PY_COUNTER);

    let fixed = json(
        &tear_py(
            project.path(),
            &[
                "test",
                "--host",
                "python3 counter.tear.py",
                "--fixed",
                "--runs",
                "10",
            ],
        ),
        0,
    );
    assert_eq!(fixed["status"], "pass", "{fixed}");

    let bug = json(
        &tear_py(
            project.path(),
            &[
                "test",
                "--host",
                "python3 counter.tear.py",
                "--plant-bug",
                "--runs",
                "40",
                "--seed",
                "1",
            ],
        ),
        1,
    );
    assert_eq!(bug["status"], "fail", "{bug}");
    assert_eq!(
        bug["failure"]["origin"]["operator"], "assert:count-agrees",
        "{bug}"
    );
}
