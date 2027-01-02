#![cfg(unix)]
//! Rule-based tests for Python targets in `tear test` (Rules 1–4 and all 5 Python table rows).

mod support;

use serde_json::Value;
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use support::{fixtures, json, printed_replay, repo_root, said, target_dir, tear_bin, Project};

const PY_COUNTER: &str = r#"import os, sys
from tear_host import Choice, Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests
class CounterHost(Host):
    def open(self, ctx: HostCtx): return {"n": 0, "bug": ctx.bug == "skip", "prefix": os.path.realpath(sys.prefix)}
    def act(self, app, action, ctx: HostCtx):
        app["n"] += (2 if app["bug"] and app["n"] == 2 else 1) if action["kind"] == "inc" else -1
        return app["n"]
    def observe(self, app, ctx: HostCtx): return {"n": app["n"], "prefix": app["prefix"]}
class CounterTest(Test):
    def __init__(self, tid="py-counter"): self._id = tid
    def info(self) -> TestInfo: return TestInfo(id=self._id, max_steps=6, bug="skip", hosts=["counter"])
    def hosts(self): return {"counter": CounterHost()}
    def state(self): return 0
    def choices(self, w: World):
        return [Choice.exact({"kind": "inc"})] + ([Choice.exact({"kind": "dec"})] if w.state > 0 else [])
    def act(self, w: World, action):
        w.state += 1 if action["kind"] == "inc" else -1; w.send("counter", action)
    def check(self, w: World):
        snap = w.snapshot("counter"); expect_eq("count-agrees", w.state, snap["n"])
        if "EXPECTED_PREFIX" in os.environ:
            expect_eq("prefix", os.path.realpath(os.environ["EXPECTED_PREFIX"]), snap["prefix"])
serve_tests([CounterTest(i) for i in os.getenv("IDS", "py-counter").split(",")])
"#;

fn py_src() -> PathBuf {
    repo_root().join("hosts/python/src")
}
fn rust_target() -> PathBuf {
    target_dir()
        .parent()
        .unwrap()
        .join("tear-cli-mixed-rust-host")
}
fn run(bin: &Path, cwd: &Path, args: &[&str], env: &[(&str, &OsStr)]) -> Output {
    let mut cmd = Command::new(bin);
    cmd.current_dir(cwd).args(args);
    for k in ["TEAR_PYTHON", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH"] {
        cmd.env_remove(k);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}
fn run_json(bin: &Path, cwd: &Path, args: &[&str], env: &[(&str, &OsStr)], code: i32) -> Value {
    let mut full = vec!["--json"];
    full.extend_from_slice(args);
    json(&run(bin, cwd, &full, env), code)
}
fn run_py(cwd: &Path, args: &[&str], extra: &[(&str, &OsStr)], code: i32) -> Value {
    let src = py_src();
    let mut env = vec![("PYTHONPATH", src.as_os_str())];
    env.extend_from_slice(extra);
    run_json(&tear_bin(), cwd, args, &env, code)
}
fn ids(rep: &Value) -> BTreeSet<String> {
    if let Some(arr) = rep["tests"].as_array() {
        arr.iter()
            .map(|t| t["test"].as_str().unwrap().into())
            .collect()
    } else {
        BTreeSet::from([rep["testId"].as_str().unwrap().into()])
    }
}
fn create_venv(dir: &Path, with_pkg: bool) {
    let out = Command::new("python3")
        .args(["-m", "venv", "--without-pip"])
        .arg(dir)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", said(&out));
    if with_pkg {
        let q = "import sysconfig; print(sysconfig.get_path('purelib'))";
        let site = Command::new(dir.join("bin/python3"))
            .args(["-c", q])
            .output()
            .unwrap();
        let site_dir = PathBuf::from(String::from_utf8_lossy(&site.stdout).trim());
        std::fs::write(
            site_dir.join("tear_host.pth"),
            format!("{}\n", py_src().display()),
        )
        .unwrap();
    }
}
fn install_crate(p: &Project, dir: &str) {
    let c = repo_root().join("crates");
    let toml = format!(
        "[package]\nname=\"tear-cli-mixed-host\"\nversion=\"0.1.0\"\nedition=\"2021\"\npublish=false\n\
         [workspace]\n[dependencies]\nserde_json=\"1\"\ntear-protocol={{path={:?}}}\n\
         tear-host={{path={:?},optional=true}}\n",
        c.join("tear-protocol"), c.join("tear-host"),
    );
    p.write(&format!("{dir}/Cargo.toml"), &toml);
    p.copy(
        &format!("{dir}/Cargo.lock"),
        &support::fixture("rust-host/Cargo.lock"),
    );
    p.copy(
        &format!("{dir}/src/main.rs"),
        &support::fixture("rust-host/src/main.rs"),
    );
}

#[test]
fn rule1_existing_targets_and_discovery_match_base_behavior() {
    let (rt, bin) = (rust_target(), tear_bin());
    let rt_env = [("CARGO_TARGET_DIR", rt.as_os_str())];

    let p = Project::new();
    install_crate(&p, "crate-pkg");
    p.install("crate-pkg/ts/counter.tear.ts", fixtures::COUNTER);
    p.install("crate-pkg/py/counter.tear.py", PY_COUNTER);
    let rec = p.path().join("rec");
    let args = [
        "test",
        "crate-pkg",
        "--runs",
        "1",
        "--record",
        rec.to_str().unwrap(),
    ];
    let env = [
        ("CARGO_TARGET_DIR", rt.as_os_str()),
        ("TEAR_BUN", OsStr::new("/no/bun")),
    ];
    let rep = run_json(&bin, p.path(), &args, &env, 0);
    assert_eq!(rep["testId"], "rust-counter");
    assert!(rep.get("tests").is_none());

    let ts = Project::new();
    ts.install("root.tear.ts", fixtures::COUNTER);
    for (rel, id) in [
        ("venv/a.tear.ts", "venv-ts"),
        ("__pycache__/b.tear.ts", "cache-ts"),
        ("x.egg-info/c.tear.ts", "egg-ts"),
    ] {
        ts.install(rel, &fixtures::COUNTER.replace("counter-ts", id));
    }
    let ws = format!(
        "[workspace]\nresolver=\"2\"\n[workspace.dependencies]\ntear-host={{path={:?}}}\n",
        repo_root().join("crates/tear-host")
    );
    ts.write("ws/Cargo.toml", &ws);
    install_crate(&ts, "nested-crate");
    let bare = run_py(ts.path(), &["test", "--runs", "1"], &[], 0);
    assert_eq!(
        ids(&bare),
        ["counter-ts", "venv-ts", "cache-ts", "egg-ts"]
            .into_iter()
            .map(String::from)
            .collect()
    );

    let lp = Project::new();
    install_crate(&lp, ".");
    symlink(".", lp.path().join("loop")).unwrap();
    let looped = run_json(&bin, lp.path(), &["test", "--runs", "1"], &rt_env, 0);
    assert_eq!(looped["testId"], "rust-counter");
    assert!(looped.get("tests").is_none());

    let mixed = Project::new();
    mixed.install("all/counter.tear.ts", fixtures::COUNTER);
    mixed.install("all/explore.system.ts", fixtures::SYSTEM);
    mixed.install("all/counter.tear.py", PY_COUNTER);
    install_crate(&mixed, "all/rust-host");
    mixed.write("all/ws/Cargo.toml", &ws);
    let all = run_py(
        mixed.path(),
        &["test", "all", "--runs", "1", "--seed", "0", "--jobs", "2"],
        &rt_env,
        0,
    );
    assert_eq!(
        ids(&all),
        ["counter-ts", "explore-system", "py-counter", "rust-counter"]
            .into_iter()
            .map(String::from)
            .collect()
    );
    let dup = run_py(
        mixed.path(),
        &[
            "test",
            "all/counter.tear.ts",
            "all/counter.tear.ts",
            "--runs",
            "1",
        ],
        &[],
        0,
    );
    assert_eq!(dup["tests"].as_array().unwrap().len(), 2);
    let dedup = run_py(
        mixed.path(),
        &[
            "test",
            "all",
            "all/counter.tear.py",
            "--runs",
            "1",
            "--seed",
            "0",
        ],
        &rt_env,
        0,
    );
    assert_eq!(dedup["tests"].as_array().unwrap().len(), 4);
}

#[test]
fn rule2_missing_python_setup_never_stops_other_tests() {
    let (p, bin) = (Project::new(), tear_bin());
    let sentinel = p.path().join("started.txt");
    p.install("counter.tear.ts", fixtures::COUNTER);
    p.install(
        "counter.tear.py",
        &format!(
            "from pathlib import Path\nPath({:?}).write_text('x')\n{PY_COUNTER}",
            sentinel.to_string_lossy()
        ),
    );
    let tmp = tempfile::tempdir().unwrap();
    let empty = tmp.path().join("empty");
    create_venv(&empty, false);
    let ve = [("VIRTUAL_ENV", empty.as_os_str())];

    let rep = run_json(&bin, p.path(), &["test", "--runs", "1"], &ve, 0);
    assert_eq!(rep["testId"], "counter-ts");
    assert_eq!(rep["skipped"][0]["target"], "counter.tear.py");
    assert!(rep["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("tear_host"));

    let human = run(&bin, p.path(), &["test", "--runs", "1"], &ve);
    assert_eq!(human.status.code(), Some(0));
    assert!(said(&human).contains("counter.tear.py") && said(&human).contains("tear_host"));

    let _ = std::fs::remove_file(&sentinel);
    let filt = run_json(
        &bin,
        p.path(),
        &["test", "--test", "counter-ts", "--runs", "1"],
        &ve,
        0,
    );
    assert_eq!(filt["testId"], "counter-ts");
    assert!(!sentinel.exists());
    let fail = run_json(
        &bin,
        p.path(),
        &["test", "--plant-bug", "--runs", "20"],
        &ve,
        1,
    );
    assert_eq!(fail["skipped"][0]["target"], "counter.tear.py");

    let bun_dir = tmp.path().join("bun-only");
    std::fs::create_dir_all(&bun_dir).unwrap();
    let real_bun = String::from_utf8(
        Command::new("which")
            .arg(support::bun())
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    symlink(real_bun.trim(), bun_dir.join("bun")).unwrap();
    let no_py = run_json(
        &bin,
        p.path(),
        &["test", "--runs", "1"],
        &[("PATH", bun_dir.as_os_str())],
        0,
    );
    assert_eq!(no_py["testId"], "counter-ts");
    assert!(no_py["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("python3 not found"));

    for (args, env, needle) in [
        (&["test", "counter.tear.py"][..], &ve[..], "tear_host"),
        (
            &["test", "counter.tear.py"][..],
            &[("PATH", OsStr::new(""))][..],
            "python3 not found",
        ),
    ] {
        let o = run(&bin, p.path(), args, env);
        assert_eq!(o.status.code(), Some(3));
        assert!(said(&o).contains(needle));
    }

    let py_only = Project::new();
    py_only.install("only/counter.tear.py", PY_COUNTER);
    let only_err = run(&bin, py_only.path(), &["test", "only"], &ve);
    assert_eq!(only_err.status.code(), Some(3));
    assert!(said(&only_err).contains("tear_host"));

    let (broken, src) = (Project::new(), py_src());
    broken.install("counter.tear.ts", fixtures::COUNTER);
    broken.install("broken.tear.py", "raise RuntimeError('boom')\n");
    let b_out = run(
        &bin,
        broken.path(),
        &["test", "--runs", "1"],
        &[("PYTHONPATH", src.as_os_str())],
    );
    assert_eq!(b_out.status.code(), Some(3));
    assert!(said(&b_out).contains("boom"));

    let forgot = Project::new();
    forgot.install("forgot.tear.py", "import tear_host\n");
    let f_out = run(
        &bin,
        forgot.path(),
        &["test", "forgot.tear.py"],
        &[("PYTHONPATH", src.as_os_str())],
    );
    assert_eq!(f_out.status.code(), Some(3));
    assert!(said(&f_out).contains("serve_tests"));
}

#[test]
fn rule2_test_filter_skips_discovered_python_when_found_elsewhere() {
    let (p, bin, src) = (Project::new(), tear_bin(), py_src());
    let sentinel = p.path().join("broken_started.txt");
    p.install("counter.tear.ts", fixtures::COUNTER);
    p.install(
        "broken.tear.py",
        &format!(
            "from pathlib import Path\nPath({:?}).write_text('x')\nraise RuntimeError('broken py')\n",
            sentinel.to_string_lossy()
        ),
    );
    let rep = run_py(
        p.path(),
        &["test", "--test", "counter-ts", "--runs", "1"],
        &[],
        0,
    );
    assert_eq!(rep["testId"], "counter-ts");
    assert!(rep.get("skipped").is_none());
    assert!(!sentinel.exists());

    // An explicit Python file is still always looked into.
    let explicit = run(
        &bin,
        p.path(),
        &[
            "test",
            "broken.tear.py",
            "counter.tear.ts",
            "--test",
            "counter-ts",
        ],
        &[("PYTHONPATH", src.as_os_str())],
    );
    assert_eq!(explicit.status.code(), Some(3));
    assert!(said(&explicit).contains("broken py"));

    // Same id in both languages: discovered Python is not started; explicit Python runs both.
    let same = Project::new();
    let py_ran = same.path().join("py_ran.txt");
    same.install(
        "shared.tear.ts",
        &fixtures::COUNTER.replace("counter-ts", "shared-id"),
    );
    same.install(
        "shared.tear.py",
        &format!(
            "from pathlib import Path\nPath({:?}).write_text('x')\n{PY_COUNTER}",
            py_ran.to_string_lossy()
        ),
    );
    let id_env = [("IDS", OsStr::new("shared-id"))];
    let disc = run_py(
        same.path(),
        &["test", "--test", "shared-id", "--runs", "1"],
        &id_env,
        0,
    );
    assert_eq!(disc["testId"], "shared-id");
    assert!(disc["target"].as_str().unwrap().ends_with("shared.tear.ts"));
    assert!(disc.get("tests").is_none());
    assert!(!py_ran.exists());

    let both = run_py(
        same.path(),
        &[
            "test",
            "shared.tear.ts",
            "shared.tear.py",
            "--test",
            "shared-id",
            "--runs",
            "1",
        ],
        &id_env,
        0,
    );
    assert_eq!(both["tests"].as_array().unwrap().len(), 2);
    assert!(py_ran.exists());

    // Several ids of which one is only in Python: Python is queried only for the missing id.
    let multi = Project::new();
    multi.install(
        "shared.tear.ts",
        &fixtures::COUNTER.replace("counter-ts", "shared-id"),
    );
    multi.install("multi.tear.py", PY_COUNTER);
    let mix = run_py(
        multi.path(),
        &[
            "test",
            "--test",
            "shared-id",
            "--test",
            "py-only",
            "--runs",
            "1",
        ],
        &[("IDS", OsStr::new("shared-id,py-only"))],
        0,
    );
    let tests = mix["tests"].as_array().unwrap();
    assert_eq!(tests.len(), 2, "{mix}");
    let pairs: BTreeSet<(&str, bool)> = tests
        .iter()
        .map(|t| {
            (
                t["test"].as_str().unwrap(),
                t["report"]["target"]
                    .as_str()
                    .unwrap()
                    .ends_with(".tear.py"),
            )
        })
        .collect();
    assert_eq!(
        pairs,
        BTreeSet::from([("shared-id", false), ("py-only", true)])
    );

    // Requesting a Python-only id without tear_host still errors and names the skipped file.
    let tmp = tempfile::tempdir().unwrap();
    let empty = tmp.path().join("empty");
    create_venv(&empty, false);
    let miss = run(
        &bin,
        multi.path(),
        &[
            "test",
            "--test",
            "shared-id",
            "--test",
            "py-only",
            "--runs",
            "1",
        ],
        &[("VIRTUAL_ENV", empty.as_os_str())],
    );
    assert_eq!(miss.status.code(), Some(3));
    assert!(said(&miss).contains("py-only") && said(&miss).contains("tear_host"));
}

#[test]
fn rule2_unusable_python_shim_skips_discovered_python() {
    let (p, bin, tmp) = (Project::new(), tear_bin(), tempfile::tempdir().unwrap());
    let sentinel = p.path().join("started.txt");
    p.install("counter.tear.ts", fixtures::COUNTER);
    p.install(
        "counter.tear.py",
        &format!(
            "from pathlib import Path\nPath({:?}).write_text('x')\n{PY_COUNTER}",
            sentinel.to_string_lossy()
        ),
    );
    let shim_dir = tmp.path().join("shims");
    std::fs::create_dir_all(&shim_dir).unwrap();
    let real_bun = String::from_utf8(
        Command::new("which")
            .arg(support::bun())
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    symlink(real_bun.trim(), shim_dir.join("bun")).unwrap();
    let shim_py = shim_dir.join("python3");
    std::fs::write(
        &shim_py,
        "#!/bin/sh\necho 'pyenv: python3: command not found' >&2\nexit 127\n",
    )
    .unwrap();
    std::fs::set_permissions(&shim_py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let shim_env = [("PATH", shim_dir.as_os_str())];

    let rep = run_json(&bin, p.path(), &["test", "--runs", "1"], &shim_env, 0);
    assert_eq!(rep["testId"], "counter-ts");
    assert_eq!(rep["status"], "pass");
    assert_eq!(rep["skipped"][0]["target"], "counter.tear.py");
    assert!(rep["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("pyenv: python3: command not found"));
    assert!(!sentinel.exists());

    let human = run(&bin, p.path(), &["test", "--runs", "1"], &shim_env);
    assert_eq!(human.status.code(), Some(0));
    let out = said(&human);
    assert!(
        out.contains("skipped Python tests:") && out.contains("pyenv: python3: command not found")
    );

    let fail = run_json(
        &bin,
        p.path(),
        &["test", "--plant-bug", "--runs", "20"],
        &shim_env,
        1,
    );
    assert_eq!(fail["skipped"][0]["target"], "counter.tear.py");

    let direct = run(&bin, p.path(), &["test", "counter.tear.py"], &shim_env);
    assert_eq!(direct.status.code(), Some(3));
    assert!(said(&direct).contains("pyenv: python3: command not found"));

    let py_only = Project::new();
    py_only.install("only/counter.tear.py", PY_COUNTER);
    let only_err = run(&bin, py_only.path(), &["test", "only"], &shim_env);
    assert_eq!(only_err.status.code(), Some(3));
    assert!(said(&only_err).contains("pyenv: python3: command not found"));
}

#[test]
fn rule2_hanging_python_setup_times_out_and_cleans_up() {
    let (p, bin, tmp) = (Project::new(), tear_bin(), tempfile::tempdir().unwrap());
    let sentinel = p.path().join("started.txt");
    p.install("counter.tear.ts", fixtures::COUNTER);
    p.install(
        "counter.tear.py",
        &format!(
            "from pathlib import Path\nPath({:?}).write_text('x')\n{PY_COUNTER}",
            sentinel.to_string_lossy()
        ),
    );
    let shim_dir = tmp.path().join("shims");
    std::fs::create_dir_all(&shim_dir).unwrap();
    let real_bun = String::from_utf8(
        Command::new("which")
            .arg(support::bun())
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    symlink(real_bun.trim(), shim_dir.join("bun")).unwrap();

    let wait_gone = |pid_file: &Path| {
        let pid = std::fs::read_to_string(pid_file).unwrap();
        let pid = pid.trim();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while Command::new("kill")
            .args(["-0", pid])
            .status()
            .is_ok_and(|s| s.success())
        {
            assert!(
                std::time::Instant::now() < deadline,
                "process {pid} still alive"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };

    let sleep_bin =
        String::from_utf8(Command::new("which").arg("sleep").output().unwrap().stdout).unwrap();
    let sleep_bin = sleep_bin.trim();

    // Case A: python3 hangs and has a sleeping child; both must be killed at timeout.
    let (py_pid, child_pid) = (tmp.path().join("py.pid"), tmp.path().join("child.pid"));
    let shim_py = shim_dir.join("python3");
    std::fs::write(
        &shim_py,
        format!(
            "#!/bin/sh\necho $$ > {:?}\n{sleep_bin} 10 &\necho $! > {:?}\nwait\n",
            py_pid, child_pid
        ),
    )
    .unwrap();
    std::fs::set_permissions(&shim_py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let env = [
        ("PATH", shim_dir.as_os_str()),
        ("TEAR_CALL_TIMEOUT_MS", OsStr::new("1000")),
    ];

    let started = std::time::Instant::now();
    let rep = run_json(&bin, p.path(), &["test", "--runs", "1"], &env, 0);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
    assert_eq!(rep["testId"], "counter-ts");
    assert_eq!(rep["status"], "pass");
    assert_eq!(rep["skipped"][0]["target"], "counter.tear.py");
    let reason = rep["skipped"][0]["reason"].as_str().unwrap();
    assert!(reason.contains("timed out after 1 second"), "{reason}");
    assert!(!sentinel.exists());
    wait_gone(&py_pid);
    wait_gone(&child_pid);

    let human = run(&bin, p.path(), &["test", "--runs", "1"], &env);
    assert_eq!(human.status.code(), Some(0));
    let out = said(&human);
    assert!(
        out.contains("skipped Python tests:")
            && out.contains("counter.tear.py")
            && out.contains("timed out"),
        "{out}"
    );
    wait_gone(&py_pid);
    wait_gone(&child_pid);

    let py_only = Project::new();
    py_only.install("only/counter.tear.py", PY_COUNTER);
    let only_err = run(&bin, py_only.path(), &["test", "only"], &env);
    assert_eq!(only_err.status.code(), Some(3));
    assert!(
        said(&only_err).contains("only/counter.tear.py") && said(&only_err).contains("timed out")
    );
    wait_gone(&py_pid);
    wait_gone(&child_pid);

    // Case B: python3 exits immediately, but a child keeps stdout/stderr open.
    let holder_pid = tmp.path().join("holder.pid");
    std::fs::write(
        &shim_py,
        format!(
            "#!/bin/sh\n{sleep_bin} 10 &\necho $! > {:?}\necho 'shim exited' >&2\nexit 1\n",
            holder_pid
        ),
    )
    .unwrap();
    std::fs::set_permissions(&shim_py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let started = std::time::Instant::now();
    let rep_b = run_json(&bin, p.path(), &["test", "--runs", "1"], &env, 0);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
    assert_eq!(rep_b["testId"], "counter-ts");
    assert_eq!(rep_b["skipped"][0]["target"], "counter.tear.py");
    assert!(rep_b["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("shim exited"));
    wait_gone(&holder_pid);
}

#[test]
fn rule3_row1_tear_python() {
    let (p, tmp) = (Project::new(), tempfile::tempdir().unwrap());
    p.install("env.tear.py", PY_COUNTER);
    let (wanted, other) = (tmp.path().join("wanted"), tmp.path().join("other"));
    create_venv(&wanted, true);
    create_venv(&other, false);
    let py = wanted.join("bin/python3");
    let env = [
        ("TEAR_PYTHON", py.as_os_str()),
        ("VIRTUAL_ENV", other.as_os_str()),
        ("CONDA_PREFIX", other.as_os_str()),
        ("EXPECTED_PREFIX", wanted.as_os_str()),
    ];
    assert_eq!(
        run_json(
            &tear_bin(),
            p.path(),
            &["test", "env.tear.py", "--runs", "1"],
            &env,
            0
        )["status"],
        "pass"
    );
}

#[test]
fn rule3_row2_active_venv_and_uv_run() {
    let (p, tmp) = (Project::new(), tempfile::tempdir().unwrap());
    p.install("env.tear.py", PY_COUNTER);
    let venv = tmp.path().join("active-venv");
    create_venv(&venv, true);
    let env = [
        ("VIRTUAL_ENV", venv.as_os_str()),
        ("EXPECTED_PREFIX", venv.as_os_str()),
    ];
    assert_eq!(
        run_json(
            &tear_bin(),
            p.path(),
            &["test", "env.tear.py", "--runs", "1"],
            &env,
            0
        )["status"],
        "pass"
    );
    if Command::new("uv")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let (py, bin) = (venv.join("bin/python3"), tear_bin());
        let args = [
            "run",
            "--no-project",
            "--python",
            py.to_str().unwrap(),
            bin.to_str().unwrap(),
            "--json",
            "test",
            "env.tear.py",
            "--runs",
            "1",
        ];
        let out = run(
            Path::new("uv"),
            p.path(),
            &args,
            &[("EXPECTED_PREFIX", venv.as_os_str())],
        );
        assert_eq!(json(&out, 0)["status"], "pass");
    }
}

#[test]
fn rule3_row3_conda_and_pyenv_with_tool_installed_tear() {
    let (p, tmp) = (Project::new(), tempfile::tempdir().unwrap());
    p.install("env.tear.py", PY_COUNTER);
    let tool = tmp.path().join("tool-venv");
    create_venv(&tool, false);
    std::fs::copy(tear_bin(), tool.join("bin/tear")).unwrap();
    let tbin = tmp.path().join("tbin");
    std::fs::create_dir_all(&tbin).unwrap();
    let shim = tbin.join("tear");
    symlink(tool.join("bin/tear"), &shim).unwrap();

    let conda = tmp.path().join("conda");
    create_venv(&conda, true);
    let c_env = [
        ("CONDA_PREFIX", conda.as_os_str()),
        ("EXPECTED_PREFIX", conda.as_os_str()),
    ];
    assert_eq!(
        run_json(
            &shim,
            p.path(),
            &["test", "env.tear.py", "--runs", "1"],
            &c_env,
            0
        )["status"],
        "pass"
    );

    let (pyenv, shims) = (tmp.path().join("pyenv"), tmp.path().join("shims"));
    create_venv(&pyenv, true);
    std::fs::create_dir_all(&shims).unwrap();
    let py = shims.join("python3");
    std::fs::write(
        &py,
        format!("#!/bin/sh\nexec {:?} \"$@\"\n", pyenv.join("bin/python3")),
    )
    .unwrap();
    std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths([&tbin, &shims]).unwrap();
    let p_env = [
        ("PATH", path.as_os_str()),
        ("EXPECTED_PREFIX", pyenv.as_os_str()),
    ];
    assert_eq!(
        run_json(
            Path::new("tear"),
            p.path(),
            &["test", "env.tear.py", "--runs", "1"],
            &p_env,
            0
        )["status"],
        "pass"
    );
}

#[test]
fn rule3_row4_direct_venv_tear() {
    let (p, tmp) = (Project::new(), tempfile::tempdir().unwrap());
    p.install("env.tear.py", PY_COUNTER);
    let (app, other) = (tmp.path().join("app"), tmp.path().join("other"));
    create_venv(&app, true);
    create_venv(&other, false);
    let direct = app.join("bin/tear");
    std::fs::copy(tear_bin(), &direct).unwrap();
    let other_bin = other.join("bin");
    let env = [
        ("PATH", other_bin.as_os_str()),
        ("EXPECTED_PREFIX", app.as_os_str()),
    ];
    assert_eq!(
        run_json(
            &direct,
            p.path(),
            &["test", "env.tear.py", "--runs", "1"],
            &env,
            0
        )["status"],
        "pass"
    );
}

#[test]
fn rule3_row5_only_python_on_path() {
    let (p, tmp) = (Project::new(), tempfile::tempdir().unwrap());
    p.install("env.tear.py", PY_COUNTER);
    let only = tmp.path().join("only");
    create_venv(&only, true);
    let standalone = tmp.path().join("tear");
    std::fs::copy(tear_bin(), &standalone).unwrap();
    let only_bin = only.join("bin");
    let env = [
        ("PATH", only_bin.as_os_str()),
        ("EXPECTED_PREFIX", only.as_os_str()),
    ];
    assert_eq!(
        run_json(
            &standalone,
            p.path(),
            &["test", "env.tear.py", "--runs", "1"],
            &env,
            0
        )["status"],
        "pass"
    );
}

#[test]
fn rule4_replay_preserves_user_spelling() {
    let p = Project::new();
    for rel in [
        "my py tests/counter.tear.py",
        "-daily.tear.py",
        "-tests/counter.tear.py",
        "driver",
    ] {
        p.install(rel, PY_COUNTER);
    }
    std::fs::create_dir_all(p.path().join("py-alias")).unwrap();
    symlink("../driver", p.path().join("py-alias/case.tear.py")).unwrap();

    let mut paths = vec![tear_bin().parent().unwrap().to_path_buf()];
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    let (sh_path, src, bin) = (std::env::join_paths(paths).unwrap(), py_src(), tear_bin());
    for (target, in_replay, json_target) in [
        (
            "my py tests/counter.tear.py",
            "'my py tests/counter.tear.py'",
            "my py tests/counter.tear.py",
        ),
        (
            "my py tests",
            "'my py tests/counter.tear.py'",
            "my py tests/counter.tear.py",
        ),
        ("./-daily.tear.py", "./-daily.tear.py", "./-daily.tear.py"),
        (
            "./-tests",
            "./-tests/counter.tear.py",
            "./-tests/counter.tear.py",
        ),
        (
            "py-alias/case.tear.py",
            "py-alias/case.tear.py",
            "py-alias/case.tear.py",
        ),
    ] {
        let args = ["test", target, "--plant-bug", "--runs", "40", "--seed", "1"];
        let human = run(&bin, p.path(), &args, &[("PYTHONPATH", src.as_os_str())]);
        assert_eq!(human.status.code(), Some(1), "{target}: {}", said(&human));
        let text = said(&human);
        let cmd = text
            .lines()
            .find_map(|l| l.trim().strip_prefix("replay:"))
            .unwrap()
            .trim();
        assert!(cmd.contains(in_replay), "{target}: {cmd}");
        let pasted = run(
            Path::new("sh"),
            p.path(),
            &["-c", cmd],
            &[
                ("PATH", sh_path.as_os_str()),
                ("PYTHONPATH", src.as_os_str()),
            ],
        );
        assert_eq!(pasted.status.code(), Some(1), "{target}: {}", said(&pasted));
        assert!(said(&pasted).contains("reproduced the failure"));

        let mut rargs = vec!["test".to_owned()];
        rargs.extend(printed_replay(&text));
        rargs.push("--twice".to_owned());
        let refs: Vec<&str> = rargs.iter().map(String::as_str).collect();
        let twice = run_py(p.path(), &refs, &[], 1);
        assert_eq!(
            (
                &twice["identical"],
                &twice["reproducedFailure"],
                &twice["target"]
            ),
            (
                &Value::Bool(true),
                &Value::Bool(true),
                &Value::String(json_target.into())
            )
        );
    }
}

#[test]
fn discovery_safety_direct_files_flags_and_host() {
    let p = Project::new();
    let sentinel = p.path().join("sentinel.txt");
    let bomb = format!(
        "from pathlib import Path\nPath({:?}).write_text('ran')\nraise SystemExit(99)\n",
        sentinel.to_string_lossy()
    );
    p.install("suite/counter.tear.py", PY_COUNTER);
    p.install("maintenance.py", &bomb);
    symlink("../maintenance.py", p.path().join("suite/alias.tear.py")).unwrap();
    for rel in [
        "suite/.hidden.tear.py",
        "suite/helper.py",
        "suite/test_app.py",
        "suite/app_test.py",
        "suite/test_tear.py",
        "suite/.venv/b.tear.py",
        "suite/venv/b.tear.py",
        "suite/custom/b.tear.py",
        "suite/conda/b.tear.py",
        "suite/__pycache__/b.tear.py",
        "suite/pkg.egg-info/b.tear.py",
    ] {
        p.install(rel, &bomb);
    }
    p.install("suite/custom/pyvenv.cfg", "home = /usr/bin\n");
    std::fs::create_dir_all(p.path().join("suite/conda/conda-meta")).unwrap();
    assert_eq!(
        run_py(p.path(), &["test", "suite", "--runs", "2"], &[], 0)["testId"],
        "py-counter"
    );
    assert!(!sentinel.exists());

    let (vr, src, bin) = (Project::new(), py_src(), tear_bin());
    vr.install("examples/pyvenv.cfg", "home = /usr/bin\n");
    vr.install("examples/vendor.tear.py", &bomb);
    for args in [&["test", "examples"][..], &["test"][..]] {
        assert_eq!(
            run(&bin, vr.path(), args, &[("PYTHONPATH", src.as_os_str())])
                .status
                .code(),
            Some(3)
        );
        assert!(!sentinel.exists());
    }

    p.install("my_test.py", PY_COUNTER);
    p.install("counter.tear.ts", fixtures::COUNTER);
    let py_bug = run_py(
        p.path(),
        &[
            "test",
            "my_test.py",
            "--plant-bug",
            "--runs",
            "40",
            "--seed",
            "1",
        ],
        &[],
        1,
    );
    let ts_bug = json(
        &p.tear(&[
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
        py_bug.as_object().unwrap().keys().collect::<BTreeSet<_>>(),
        ts_bug.as_object().unwrap().keys().collect::<BTreeSet<_>>()
    );
    assert_eq!(py_bug["failure"]["steps"].as_array().unwrap().len(), 3);
    let id_env = [("IDS", OsStr::new("alpha,beta"))];
    assert_eq!(
        run_py(
            p.path(),
            &["test", "my_test.py", "--test", "alpha", "--runs", "2"],
            &id_env,
            0
        )["testId"],
        "alpha"
    );
    let both = run_py(
        p.path(),
        &["test", "my_test.py", "--jobs", "2", "--runs", "2"],
        &id_env,
        0,
    );
    assert_eq!(
        ids(&both),
        ["alpha", "beta"].into_iter().map(String::from).collect()
    );
    assert_eq!(
        run_py(
            p.path(),
            &[
                "test",
                "--host",
                "python3 my_test.py",
                "--fixed",
                "--runs",
                "2"
            ],
            &[],
            0
        )["status"],
        "pass"
    );
}

#[test]
fn recheck_a_setup_check_matches_test_file_import_path() {
    let (bin, tmp) = (tear_bin(), tempfile::tempdir().unwrap());
    let (with_pkg, no_pkg) = (tmp.path().join("with-pkg"), tmp.path().join("no-pkg"));
    create_venv(&with_pkg, true);
    create_venv(&no_pkg, false);
    let ve_ok = [("VIRTUAL_ENV", with_pkg.as_os_str())];
    let ve_no = [("VIRTUAL_ENV", no_pkg.as_os_str())];

    // Row 1: tear_host installed; logging.py or broken tear_host.py in cwd; test in tests/ runs.
    for shadow in ["logging.py", "tear_host.py"] {
        let p = Project::new();
        let marker = p.path().join("marker");
        p.install("counter.tear.ts", fixtures::COUNTER);
        p.install("tests/check.tear.py", PY_COUNTER);
        p.install(
            shadow,
            &format!(
                "open({:?}, 'w').close()\nraise RuntimeError('cwd shadow')\n",
                marker.to_string_lossy()
            ),
        );
        let rep = run_json(
            &bin,
            p.path(),
            &["test", "--bug-name", "skip", "--runs", "40", "--seed", "1"],
            &ve_ok,
            1,
        );
        assert_eq!(
            ids(&rep),
            BTreeSet::from(["counter-ts".into(), "py-counter".into()])
        );
        assert!(rep.get("skipped").is_none(), "{shadow}: {rep}");
        assert!(!marker.exists(), "{shadow} in cwd was executed");
    }

    // Row 2: tear_host not installed; tear_host.py in cwd; test in tests/ is skipped, TS runs.
    let p2 = Project::new();
    let marker2 = p2.path().join("marker");
    p2.install("counter.tear.ts", fixtures::COUNTER);
    p2.install("tests/check.tear.py", PY_COUNTER);
    p2.install(
        "tear_host.py",
        &format!("open({:?}, 'w').close()\n", marker2.to_string_lossy()),
    );
    let rep2 = run_json(&bin, p2.path(), &["test", "--runs", "1"], &ve_no, 0);
    assert_eq!(rep2["testId"], "counter-ts");
    assert_eq!(rep2["skipped"][0]["target"], "tests/check.tear.py");
    assert!(rep2["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("tear_host"));
    assert!(!marker2.exists(), "cwd tear_host.py was executed");

    // Row 3: tear_host only beside the test file -> test runs.
    let p3 = Project::new();
    p3.install("counter.tear.ts", fixtures::COUNTER);
    p3.install("tests/check.tear.py", PY_COUNTER);
    symlink(
        py_src().join("tear_host"),
        p3.path().join("tests/tear_host"),
    )
    .unwrap();
    let rep3 = run_json(
        &bin,
        p3.path(),
        &["test", "--bug-name", "skip", "--runs", "40", "--seed", "1"],
        &ve_no,
        1,
    );
    assert_eq!(
        ids(&rep3),
        BTreeSet::from(["counter-ts".into(), "py-counter".into()])
    );
    assert!(rep3.get("skipped").is_none(), "{rep3}");

    // Row 4: two test folders, tear_host beside only one -> one runs, other skipped with reason.
    let p4 = Project::new();
    p4.install("a/one.tear.py", PY_COUNTER);
    p4.install("b/two.tear.py", PY_COUNTER);
    symlink(py_src().join("tear_host"), p4.path().join("a/tear_host")).unwrap();
    let rep4 = run_json(&bin, p4.path(), &["test", "--runs", "1"], &ve_no, 0);
    assert_eq!(rep4["testId"], "py-counter");
    assert_eq!(rep4["target"], "a/one.tear.py");
    assert_eq!(rep4["skipped"][0]["target"], "b/two.tear.py");
    assert!(rep4["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("tear_host"));

    // Row 5: python3 never answers, many test files in different folders -> one wait, all skipped.
    let p5 = Project::new();
    p5.install("counter.tear.ts", fixtures::COUNTER);
    for rel in ["a/one.tear.py", "b/two.tear.py", "c/three.tear.py"] {
        p5.install(rel, PY_COUNTER);
    }
    let shim_dir = tmp.path().join("hang-shims");
    std::fs::create_dir_all(&shim_dir).unwrap();
    let real_bun = String::from_utf8(
        Command::new("which")
            .arg(support::bun())
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let sleep_bin =
        String::from_utf8(Command::new("which").arg("sleep").output().unwrap().stdout).unwrap();
    symlink(real_bun.trim(), shim_dir.join("bun")).unwrap();
    let shim_py = shim_dir.join("python3");
    std::fs::write(
        &shim_py,
        format!("#!/bin/sh\nexec {} 10\n", sleep_bin.trim()),
    )
    .unwrap();
    std::fs::set_permissions(&shim_py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let hang_env = [
        ("PATH", shim_dir.as_os_str()),
        ("TEAR_CALL_TIMEOUT_MS", OsStr::new("800")),
    ];
    let started = std::time::Instant::now();
    let rep5 = run_json(&bin, p5.path(), &["test", "--runs", "1"], &hang_env, 0);
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(2000),
        "waited more than once: {elapsed:?}"
    );
    assert_eq!(rep5["testId"], "counter-ts");
    let skipped = rep5["skipped"].as_array().unwrap();
    assert_eq!(skipped.len(), 3, "{rep5}");
}

#[test]
fn recheck_b_setup_timeout_does_not_consume_time_budget() {
    let (p, bin, tmp) = (Project::new(), tear_bin(), tempfile::tempdir().unwrap());
    p.install("counter.tear.ts", fixtures::COUNTER);
    p.install("check.tear.py", PY_COUNTER);
    let shim_dir = tmp.path().join("shims");
    std::fs::create_dir_all(&shim_dir).unwrap();
    let real_bun = String::from_utf8(
        Command::new("which")
            .arg(support::bun())
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let sleep_bin =
        String::from_utf8(Command::new("which").arg("sleep").output().unwrap().stdout).unwrap();
    symlink(real_bun.trim(), shim_dir.join("bun")).unwrap();
    let shim_py = shim_dir.join("python3");
    std::fs::write(
        &shim_py,
        format!("#!/bin/sh\nexec {} 10\n", sleep_bin.trim()),
    )
    .unwrap();
    std::fs::set_permissions(&shim_py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let env = [
        ("PATH", shim_dir.as_os_str()),
        ("TEAR_CALL_TIMEOUT_MS", OsStr::new("1500")),
    ];

    let bug = run_json(
        &bin,
        p.path(),
        &[
            "test",
            "--time",
            "1s",
            "--runs",
            "20",
            "--plant-bug",
            "--seed",
            "1",
        ],
        &env,
        1,
    );
    assert_eq!(bug["status"], "fail");
    assert!(bug["runs"].as_u64().unwrap() >= 1);
    assert_eq!(bug["skipped"][0]["target"], "check.tear.py");

    let ok = run_json(
        &bin,
        p.path(),
        &["test", "--time", "1s", "--runs", "1", "--fixed"],
        &env,
        0,
    );
    assert_eq!(ok["status"], "pass");
    assert_eq!(ok["runs"], 1);
}

#[test]
fn recheck_c_double_slash_relative_replay_stays_relative() {
    let (p, bin, src) = (Project::new(), tear_bin(), py_src());
    p.install("check.tear.py", PY_COUNTER);
    p.install("nested/check.tear.py", PY_COUNTER);
    let mut paths = vec![bin.parent().unwrap().to_path_buf()];
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    let sh_path = std::env::join_paths(paths).unwrap();

    for (arg, want_target) in [
        (".//check.tear.py", "check.tear.py"),
        (".//nested", "nested/check.tear.py"),
    ] {
        let human = run(
            &bin,
            p.path(),
            &["test", arg, "--plant-bug", "--runs", "40", "--seed", "1"],
            &[("PYTHONPATH", src.as_os_str())],
        );
        assert_eq!(human.status.code(), Some(1), "{arg}: {}", said(&human));
        let text = said(&human);
        let cmd = text
            .lines()
            .find_map(|l| l.trim().strip_prefix("replay:"))
            .unwrap()
            .trim();
        assert!(!cmd.contains(&format!(" /{want_target}")), "{arg}: {cmd}");
        let pasted = run(
            Path::new("sh"),
            p.path(),
            &["-c", cmd],
            &[
                ("PATH", sh_path.as_os_str()),
                ("PYTHONPATH", src.as_os_str()),
            ],
        );
        assert_eq!(pasted.status.code(), Some(1), "{arg}: {}", said(&pasted));
        assert!(said(&pasted).contains("reproduced the failure"));
    }

    let rec = p.path().join("rec");
    let rep = run_py(
        p.path(),
        &[
            "test",
            ".//check.tear.py",
            "--runs",
            "1",
            "--record",
            rec.to_str().unwrap(),
        ],
        &[],
        0,
    );
    assert_eq!(rep["target"], "check.tear.py");
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(rec.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["system"], "check.tear.py");
    assert!(
        manifest["replayCommand"]
            .as_str()
            .unwrap()
            .starts_with("tear test check.tear.py "),
        "{manifest}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn recheck_d_symlink_to_non_utf8_tear_py_is_discovered() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let p = Project::new();
    p.install("suite/counter.tear.ts", fixtures::COUNTER);
    let raw_test = p
        .path()
        .join(OsString::from_vec(b"caf\xe9.tear.py".to_vec()));
    let raw_other = p.path().join(OsString::from_vec(b"caf\xe9.py".to_vec()));
    std::fs::write(&raw_test, PY_COUNTER).unwrap();
    std::fs::write(&raw_other, "raise SystemExit(99)\n").unwrap();
    symlink(
        OsString::from_vec(b"../caf\xe9.tear.py".to_vec()),
        p.path().join("suite/order.tear.py"),
    )
    .unwrap();
    symlink(
        OsString::from_vec(b"../caf\xe9.py".to_vec()),
        p.path().join("suite/skip.tear.py"),
    )
    .unwrap();

    let rep = run_py(
        p.path(),
        &[
            "test",
            "suite",
            "--bug-name",
            "skip",
            "--runs",
            "40",
            "--seed",
            "1",
        ],
        &[],
        1,
    );
    assert_eq!(
        ids(&rep),
        BTreeSet::from(["counter-ts".into(), "py-counter".into()])
    );
}

#[test]
fn recheck_e_deep_symlink_does_not_hide_shorter_rust_crate() {
    let (p, rt) = (Project::new(), rust_target());
    let rt_env = [("CARGO_TARGET_DIR", rt.as_os_str())];
    p.install("counter.tear.ts", fixtures::COUNTER);
    install_crate(&p, "z/pkg");
    std::fs::create_dir_all(p.path().join("a/b/c")).unwrap();
    symlink("../../../z", p.path().join("a/b/c/link")).unwrap();

    let rep = run_py(p.path(), &["test", ".", "--runs", "1"], &rt_env, 0);
    assert_eq!(
        ids(&rep),
        BTreeSet::from(["counter-ts".into(), "rust-counter".into()])
    );
    let only = run_py(
        p.path(),
        &["test", ".", "--test", "rust-counter", "--runs", "1"],
        &rt_env,
        0,
    );
    assert_eq!(only["testId"], "rust-counter");
}

#[test]
fn recheck_a_broken_install_old_python_empty_dir_and_local_module() {
    let (bin, tmp) = (tear_bin(), tempfile::tempdir().unwrap());
    let (broken_venv, no_pkg, ok_venv) = (
        tmp.path().join("broken-venv"),
        tmp.path().join("no-pkg"),
        tmp.path().join("ok-venv"),
    );
    create_venv(&broken_venv, false);
    create_venv(&no_pkg, false);
    create_venv(&ok_venv, true);

    // 1. Installed tear_host whose __init__.py raises ImportError -> error naming the file (exit 3).
    let q = "import sysconfig; print(sysconfig.get_path('purelib'))";
    let site = Command::new(broken_venv.join("bin/python3"))
        .args(["-c", q])
        .output()
        .unwrap();
    let site_pkg = PathBuf::from(String::from_utf8_lossy(&site.stdout).trim()).join("tear_host");
    std::fs::create_dir_all(&site_pkg).unwrap();
    std::fs::write(
        site_pkg.join("__init__.py"),
        "raise ImportError('broken wheel install')\n",
    )
    .unwrap();

    let p1 = Project::new();
    p1.install("counter.tear.ts", fixtures::COUNTER);
    p1.install("tests/check.tear.py", PY_COUNTER);
    let out1 = run(
        &bin,
        p1.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", broken_venv.as_os_str())],
    );
    assert_eq!(out1.status.code(), Some(3), "{}", said(&out1));
    assert!(
        said(&out1).contains("tests/check.tear.py"),
        "{}",
        said(&out1)
    );
    assert!(
        said(&out1).contains("broken wheel install"),
        "{}",
        said(&out1)
    );

    // 2. Incompatible Python version (like Python 3.9 failing to import tear_host on PYTHONPATH) -> error (exit 3).
    let incompat_dir = tmp.path().join("incompat-py");
    std::fs::create_dir_all(incompat_dir.join("tear_host")).unwrap();
    std::fs::write(
        incompat_dir.join("tear_host/__init__.py"),
        "raise TypeError(\"unsupported operand type(s) for |: 'type' and 'NoneType'\")\n",
    )
    .unwrap();
    let out2 = run(
        &bin,
        p1.path(),
        &["test", "--runs", "1"],
        &[
            ("VIRTUAL_ENV", no_pkg.as_os_str()),
            ("PYTHONPATH", incompat_dir.as_os_str()),
        ],
    );
    assert_eq!(out2.status.code(), Some(3), "{}", said(&out2));
    assert!(
        said(&out2).contains("tests/check.tear.py"),
        "{}",
        said(&out2)
    );
    assert!(said(&out2).contains("TypeError"), "{}", said(&out2));

    // 3. tear_host not installed + empty folder tests/tear_host/ beside test -> error (exit 3).
    let p3 = Project::new();
    p3.install("counter.tear.ts", fixtures::COUNTER);
    p3.install("tests/check.tear.py", PY_COUNTER);
    std::fs::create_dir_all(p3.path().join("tests/tear_host")).unwrap();
    let out3 = run(
        &bin,
        p3.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", no_pkg.as_os_str())],
    );
    assert_eq!(out3.status.code(), Some(3), "{}", said(&out3));
    assert!(
        said(&out3).contains("tests/check.tear.py"),
        "{}",
        said(&out3)
    );
    assert!(said(&out3).contains("serve_tests"), "{}", said(&out3));

    // 4a. Broken tear_host.py beside the test file -> error (exit 3), not skipped.
    let p4a = Project::new();
    p4a.install("counter.tear.ts", fixtures::COUNTER);
    p4a.install("tests/check.tear.py", PY_COUNTER);
    p4a.install(
        "tests/tear_host.py",
        "raise RuntimeError('local tear_host broke')\n",
    );
    let out4a = run(
        &bin,
        p4a.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", ok_venv.as_os_str())],
    );
    assert_eq!(out4a.status.code(), Some(3), "{}", said(&out4a));
    assert!(said(&out4a).contains("local tear_host broke"));

    // 4b. Shadowing logging.py beside the test file -> error (exit 3), not skipped.
    let p4b = Project::new();
    p4b.install("counter.tear.ts", fixtures::COUNTER);
    p4b.install("tests/check.tear.py", PY_COUNTER);
    p4b.install("tests/logging.py", "pass\n");
    let out4b = run(
        &bin,
        p4b.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", ok_venv.as_os_str())],
    );
    assert_eq!(out4b.status.code(), Some(3), "{}", said(&out4b));
    assert!(said(&out4b).contains("logging"));
}

#[test]
fn recheck_b_non_python_planning_still_counts_toward_time_budget() {
    let (p, bin, src) = (Project::new(), tear_bin(), py_src());
    p.install("counter.tear.py", PY_COUNTER);
    let marker = p.path().join("described");
    let host_script = p.path().join("slow_host.sh");
    let sleep_bin =
        String::from_utf8(Command::new("which").arg("sleep").output().unwrap().stdout).unwrap();
    // Sleep 1.2s only on the first invocation (describe inside plans_for), then run fast on trials.
    std::fs::write(
        &host_script,
        format!(
            "#!/bin/sh\nif [ ! -f {:?} ]; then : > {:?}; {} 1.2; fi\nexec python3 counter.tear.py\n",
            marker,
            marker,
            sleep_bin.trim()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&host_script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let host_cmd = host_script.to_str().unwrap();
    let rep = run_json(
        &bin,
        p.path(),
        &["test", "--host", host_cmd, "--time", "1s", "--runs", "5"],
        &[("PYTHONPATH", src.as_os_str())],
        2,
    );
    assert_eq!(rep["status"], "unknown");
    assert_eq!(rep["runs"], 0);
    assert_eq!(rep["timeBudgetReached"], true);
}

#[test]
fn recheck_a_hang_in_one_folder_is_error_not_global_skip() {
    let (p, bin, tmp) = (Project::new(), tear_bin(), tempfile::tempdir().unwrap());
    let venv = tmp.path().join("venv");
    create_venv(&venv, true);
    p.install("counter.tear.ts", fixtures::COUNTER);
    p.install("a/a.tear.py", PY_COUNTER);
    p.install("a/tear_host.py", "import time\ntime.sleep(10)\n");
    p.install("z/z.tear.py", PY_COUNTER);

    let env = [
        ("VIRTUAL_ENV", venv.as_os_str()),
        ("TEAR_CALL_TIMEOUT_MS", OsStr::new("1000")),
    ];
    let out = run(
        &bin,
        p.path(),
        &["test", "--bug-name", "skip", "--runs", "1"],
        &env,
    );
    assert_eq!(out.status.code(), Some(3), "{}", said(&out));
    assert!(said(&out).contains("a/a.tear.py"), "{}", said(&out));
}

#[test]
fn recheck_a_venv_inside_test_folder_does_not_count_as_local_module() {
    let bin = tear_bin();
    let site_of = |venv: &Path| {
        let q = "import sysconfig; print(sysconfig.get_path('purelib'))";
        let out = Command::new(venv.join("bin/python3"))
            .args(["-c", q])
            .output()
            .unwrap();
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    };

    // 1. .venv in project root has a broken tear_host (__init__.py raises ImportError) -> error (exit 3).
    let p1 = Project::new();
    p1.install("counter.tear.ts", fixtures::COUNTER);
    p1.install("check.tear.py", PY_COUNTER);
    let v1 = p1.path().join(".venv");
    create_venv(&v1, false);
    let pkg1 = site_of(&v1).join("tear_host");
    std::fs::create_dir_all(&pkg1).unwrap();
    std::fs::write(
        pkg1.join("__init__.py"),
        "raise ImportError('broken root venv')\n",
    )
    .unwrap();
    let out1 = run(
        &bin,
        p1.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", v1.as_os_str())],
    );
    assert_eq!(out1.status.code(), Some(3), "{}", said(&out1));
    assert!(said(&out1).contains("check.tear.py"), "{}", said(&out1));
    assert!(said(&out1).contains("broken root venv"), "{}", said(&out1));

    // 2. .venv in project root + .pth importing a startup module + incompatible PYTHONPATH tear_host -> error (exit 3).
    let p2 = Project::new();
    p2.install("counter.tear.ts", fixtures::COUNTER);
    p2.install("check.tear.py", PY_COUNTER);
    let v2 = p2.path().join(".venv");
    create_venv(&v2, false);
    let s2 = site_of(&v2);
    std::fs::write(s2.join("startup_mod.py"), "X = 1\n").unwrap();
    std::fs::write(s2.join("startup.pth"), "import startup_mod\n").unwrap();
    let incompat = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(incompat.path().join("tear_host")).unwrap();
    std::fs::write(
        incompat.path().join("tear_host/__init__.py"),
        "raise TypeError('unsupported operand')\n",
    )
    .unwrap();
    let out2 = run(
        &bin,
        p2.path(),
        &["test", "--runs", "1"],
        &[
            ("VIRTUAL_ENV", v2.as_os_str()),
            ("PYTHONPATH", incompat.path().as_os_str()),
        ],
    );
    assert_eq!(out2.status.code(), Some(3), "{}", said(&out2));
    assert!(said(&out2).contains("check.tear.py"), "{}", said(&out2));
    assert!(said(&out2).contains("TypeError"), "{}", said(&out2));

    // 3. .venv in project root has no tear_host, .pth imports a module in site-packages -> skipped.
    let rep3 = run_json(
        &bin,
        p2.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", v2.as_os_str())],
        0,
    );
    assert_eq!(rep3["testId"], "counter-ts");
    assert_eq!(rep3["skipped"][0]["target"], "check.tear.py");
    assert!(rep3["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("tear_host"));

    // 4. .venv in project root has no tear_host, .pth adds project root and imports a root package.
    let p4 = Project::new();
    p4.install("counter.tear.ts", fixtures::COUNTER);
    p4.install("check.tear.py", PY_COUNTER);
    p4.install("rootpkg/__init__.py", "VALUE = 42\n");
    let v4 = p4.path().join(".venv");
    create_venv(&v4, false);
    let s4 = site_of(&v4);
    std::fs::write(
        s4.join("rootpkg.pth"),
        format!("{}\nimport rootpkg\n", p4.path().display()),
    )
    .unwrap();
    let rep4 = run_json(
        &bin,
        p4.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", v4.as_os_str())],
        0,
    );
    assert_eq!(rep4["testId"], "counter-ts");
    assert_eq!(rep4["skipped"][0]["target"], "check.tear.py");
    assert!(rep4["skipped"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("tear_host"));
}

#[test]
fn recheck2_import_paths_and_chained_missing_tear_host() {
    let (bin, tmp, src) = (tear_bin(), tempfile::tempdir().unwrap(), py_src());
    let no_pkg = tmp.path().join("no-pkg");
    create_venv(&no_pkg, false);

    let copy_tear_host = |dest: &Path| {
        fn copy_dir(from: &Path, to: &Path) {
            std::fs::create_dir_all(to).unwrap();
            for entry in std::fs::read_dir(from).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name();
                if name == "__pycache__" {
                    continue;
                }
                let dst = to.join(&name);
                if entry.path().is_dir() {
                    copy_dir(&entry.path(), &dst);
                } else {
                    std::fs::copy(entry.path(), dst).unwrap();
                }
            }
        }
        copy_dir(&src.join("tear_host"), dest);
    };

    let always_fail_py = r#"from tear_host import Host, HostCtx, Test, TestInfo, World, expect_eq, serve_tests
class H(Host):
    def open(self, ctx: HostCtx): return {}
    def act(self, app, action, ctx: HostCtx): return None
    def observe(self, app, ctx: HostCtx): return {}
class T(Test):
    def info(self) -> TestInfo: return TestInfo(id="smoke", max_steps=1, bug="oops", hosts=["h"])
    def hosts(self): return {"h": H()}
    def choices(self, w: World): return []
    def act(self, w: World, action): pass
    def check(self, w: World):
        if w.bug == "oops": expect_eq("oops", 1, 2)
serve_tests([T()])
"#;

    // 1. tear_host/ in project root; tests/check.tear.py adds project root via sys.path.insert.
    let p_source = Project::new();
    p_source.install("counter.tear.ts", fixtures::COUNTER);
    copy_tear_host(&p_source.path().join("tear_host"));
    p_source.install(
        "tests/check.tear.py",
        &format!(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n{always_fail_py}"
        ),
    );
    let rep_source = run_json(
        &bin,
        p_source.path(),
        &["test", "--bug-name", "oops", "--runs", "1"],
        &[("VIRTUAL_ENV", no_pkg.as_os_str())],
        1,
    );
    assert_eq!(rep_source["status"], "fail");
    assert!(rep_source["skipped"].is_null());

    // 2. Working tear_host/ beside test, and a hanging tear_host.py on PYTHONPATH.
    let fallback = tmp.path().join("hanging-fallback");
    std::fs::create_dir_all(&fallback).unwrap();
    std::fs::write(
        fallback.join("tear_host.py"),
        "import time\ntime.sleep(30)\n",
    )
    .unwrap();
    let p_timeout = Project::new();
    p_timeout.install("counter.tear.ts", fixtures::COUNTER);
    copy_tear_host(&p_timeout.path().join("tear_host"));
    p_timeout.install("check.tear.py", always_fail_py);
    let rep_timeout = run_json(
        &bin,
        p_timeout.path(),
        &["test", "--bug-name", "oops", "--runs", "1"],
        &[
            ("VIRTUAL_ENV", no_pkg.as_os_str()),
            ("PYTHONPATH", fallback.as_os_str()),
            ("TEAR_CALL_TIMEOUT_MS", OsStr::new("1500")),
        ],
        1,
    );
    assert_eq!(rep_timeout["status"], "fail");
    assert!(rep_timeout["skipped"].is_null());

    // 3. tear_host/ beside test with only .pyc files (no .py sources).
    let p_compiled = Project::new();
    p_compiled.install("counter.tear.ts", fixtures::COUNTER);
    let compiled_pkg = p_compiled.path().join("tear_host");
    copy_tear_host(&compiled_pkg);
    let compile = Command::new(no_pkg.join("bin/python3"))
        .args(["-m", "compileall", "-q", "-b"])
        .arg(&compiled_pkg)
        .status()
        .unwrap();
    assert!(compile.success());
    fn remove_py_sources(dir: &Path) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                remove_py_sources(&path);
            } else if path.extension() == Some(OsStr::new("py")) {
                std::fs::remove_file(path).unwrap();
            }
        }
    }
    remove_py_sources(&compiled_pkg);
    p_compiled.install("check.tear.py", always_fail_py);
    let rep_compiled = run_json(
        &bin,
        p_compiled.path(),
        &["test", "--bug-name", "oops", "--runs", "1"],
        &[("VIRTUAL_ENV", no_pkg.as_os_str())],
        1,
    );
    assert_eq!(rep_compiled["status"], "fail");
    assert!(rep_compiled["skipped"].is_null());

    // 4. Chained exception: catches first ModuleNotFoundError for tear_host, adds a path,
    //    and fails on the second import -> error (exit 3), never a skip.
    let p_chained = Project::new();
    p_chained.install("counter.tear.ts", fixtures::COUNTER);
    p_chained.install(
        "fallback/tear_host.py",
        "raise RuntimeError('second import broke')\n",
    );
    p_chained.install(
        "tests/check.tear.py",
        "import sys\nfrom pathlib import Path\ntry:\n    import tear_host\nexcept ModuleNotFoundError:\n    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fallback'))\n    import tear_host\n",
    );
    let out_chained = run(
        &bin,
        p_chained.path(),
        &["test", "--runs", "1"],
        &[("VIRTUAL_ENV", no_pkg.as_os_str())],
    );
    assert_eq!(out_chained.status.code(), Some(3), "{}", said(&out_chained));
    assert!(
        said(&out_chained).contains("tests/check.tear.py"),
        "{}",
        said(&out_chained)
    );
    assert!(
        said(&out_chained).contains("second import broke"),
        "{}",
        said(&out_chained)
    );
}

#[test]
fn recheck2_multiple_tracebacks_at_exit_are_errors_not_skips() {
    let (bin, tmp) = (tear_bin(), tempfile::tempdir().unwrap());
    let no_pkg = tmp.path().join("no-pkg");
    create_venv(&no_pkg, false);
    let env = [("VIRTUAL_ENV", no_pkg.as_os_str())];

    // 1. Second import breaks and the first missing-tear_host error is printed again at exit.
    let p1 = Project::new();
    p1.install("counter.tear.ts", fixtures::COUNTER);
    p1.install(
        "tear_host/__init__.py",
        "raise RuntimeError('broken checkout helper')\n",
    );
    p1.install(
        "tests/check.tear.py",
        &format!(
            "import atexit, sys, traceback\n\
             from pathlib import Path\n\
             try:\n\
             \x20   import tear_host\n\
             except ModuleNotFoundError as missing:\n\
             \x20   atexit.register(traceback.print_exception, missing)\n\
             \x20   sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n\
             {PY_COUNTER}"
        ),
    );
    let out1 = run(&bin, p1.path(), &["test", "--runs", "1"], &env);
    assert_eq!(out1.status.code(), Some(3), "{}", said(&out1));
    assert!(
        said(&out1).contains("tests/check.tear.py"),
        "{}",
        said(&out1)
    );
    assert!(
        said(&out1).contains("broken checkout helper"),
        "{}",
        said(&out1)
    );

    // 2. Startup assertion fails and an atexit cleanup function then imports tear_host.
    let p2 = Project::new();
    p2.install("counter.tear.ts", fixtures::COUNTER);
    p2.install(
        "tests/check.tear.py",
        &format!(
            "import atexit\n\
             @atexit.register\n\
             def cleanup():\n\
             \x20   import tear_host\n\
             assert False, 'startup assertion'\n\
             {PY_COUNTER}"
        ),
    );
    let out2 = run(&bin, p2.path(), &["test", "--runs", "1"], &env);
    assert_eq!(out2.status.code(), Some(3), "{}", said(&out2));
    assert!(
        said(&out2).contains("tests/check.tear.py"),
        "{}",
        said(&out2)
    );
    assert!(said(&out2).contains("startup assertion"), "{}", said(&out2));
}
