"""Tests for the Python asyncio inventory reservation host example."""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tear_host import (
    ActRequest,
    CheckRequest,
    CloseRequest,
    ErrorKind,
    FrameReassembler,
    Limits,
    OpenRequest,
    ReplaySchedule,
    Reply,
    ReplyRequest,
    Request,
    SettleRequest,
    StepSchedules,
    Test,
    decode_reassembled_reply,
    encode_request,
    serve_tests_streams,
)

HOST_DIR = Path(__file__).resolve().parent
HOST_SCRIPT = HOST_DIR / "reservations.tear.py"
TOKEN_RE = re.compile(r"\btpbt1_[A-Za-z0-9_-]+\b")


def _load_reservations_test() -> type[Test[Any, Any]]:
    dir_str = str(HOST_DIR)
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
    spec = importlib.util.spec_from_file_location("reservations_tear", HOST_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls: type[Test[Any, Any]] = module.ReservationsTest
    return cls


ReservationsTest = _load_reservations_test()


def _find_tear_bin() -> Path | None:
    env_bin = os.environ.get("TEAR_BIN")
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file():
            return candidate
    try:
        tear_cli = importlib.import_module("tear_cli")
    except ModuleNotFoundError:
        tear_cli = None
    if tear_cli is not None:
        binary_path = getattr(tear_cli, "binary_path", None)
        if callable(binary_path):
            resolved = Path(binary_path())
            if resolved.is_file():
                return resolved
    which_bin = shutil.which("tear")
    if which_bin:
        return Path(which_bin)
    return None


def _run_requests(
    test: Test[Any, Any],
    requests: Sequence[tuple[int, Request]],
) -> list[Reply]:
    inp = io.BytesIO(
        b"".join(encode_request(req_id, req) for req_id, req in requests)
    )
    out = io.BytesIO()
    serve_tests_streams(test, inp, out)
    limits = Limits()
    reassembler = FrameReassembler(limits=limits)
    replies: list[Reply] = []
    for raw_line in out.getvalue().splitlines(keepends=True):
        if not raw_line.strip():
            continue
        frame = reassembler.push_line(raw_line)
        if frame is not None:
            replies.append(decode_reassembled_reply(frame, limits))
    reassembler.check_eof()
    return replies


def _run_tear(
    tear_bin: Path,
    extra_args: Sequence[str],
    *,
    target: Path = HOST_SCRIPT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(tear_bin), "test", str(target), *extra_args],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )


def test_in_process_check_catches_planted_bug_and_passes_when_fixed() -> None:
    """Concurrent reserves pass when locked and fail stock-conserved under the planted bug."""
    sched2 = StepSchedules(runtime=ReplaySchedule(replay=[], calls=2))

    def _trial_requests(bug: str | None) -> list[tuple[int, Request]]:
        return [
            (
                1,
                OpenRequest(
                    seed=1,
                    now_ns=100,
                    nodes=["main"],
                    urls={},
                    data_dir="",
                    bug=bug,
                ),
            ),
            (2, ActRequest(node="main", now_ns=200, action={"kind": "restock", "qty": 2})),
            (3, SettleRequest(node="main", now_ns=200)),
            (4, ReplyRequest(node="main", now_ns=200, calls=[])),
            (5, CheckRequest(now_ns=200, calls=[])),
            (
                6,
                ActRequest(
                    node="main",
                    now_ns=300,
                    action={"kind": "reserve", "qty": 2},
                    schedules=sched2,
                ),
            ),
            (
                7,
                ActRequest(
                    node="main",
                    now_ns=300,
                    action={"kind": "reserve", "qty": 2},
                    schedules=sched2,
                ),
            ),
            (8, SettleRequest(node="main", now_ns=300)),
            (9, ReplyRequest(node="main", now_ns=300, calls=[])),
            (10, CheckRequest(now_ns=300, calls=[])),
            (11, CloseRequest()),
        ]

    fixed_replies = _run_requests(ReservationsTest(), _trial_requests(bug=None))
    assert all(reply.ok for reply in fixed_replies)
    assert fixed_replies[5].result == {
        "kind": "reserved",
        "id": "res-1",
        "qty": 2,
        "stock": 0,
    }
    assert fixed_replies[6].result == {"kind": "insufficient", "available": 0}
    assert fixed_replies[7].result == {
        "stock": 0,
        "reserved": 2,
        "active": {"res-1": 2},
    }

    buggy_replies = _run_requests(
        ReservationsTest(), _trial_requests(bug="check-then-act")
    )
    check_reply = buggy_replies[9]
    assert check_reply.ok is False
    assert check_reply.error is not None
    assert check_reply.error.kind is ErrorKind.ASSERT
    assert check_reply.failure is not None
    assert check_reply.failure.name == "stock-conserved"
    assert check_reply.failure.expected == 2
    assert check_reply.failure.observed == 4


def test_tear_cli_fixed_passes() -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    result = _run_tear(tear_bin, ["--fixed", "--runs", "30"])
    assert result.returncode == 0, f"fixed run failed:\n{result.stdout}\n{result.stderr}"


def test_tear_cli_folder_discovers_only_tear_py() -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    result = _run_tear(
        tear_bin,
        ["--fixed", "--runs", "10", "--json"],
        target=HOST_DIR,
    )
    assert result.returncode == 0, f"folder run failed:\n{result.stdout}\n{result.stderr}"
    report = json.loads(result.stdout)
    assert report["testId"] == "reservations"
    assert report["status"] == "pass"


def test_tear_cli_planted_bug_shrinks_and_replays_twice_identically() -> None:
    tear_bin = _find_tear_bin()
    if tear_bin is None:
        pytest.skip("tear CLI binary not available (set TEAR_BIN to enable)")

    buggy = _run_tear(tear_bin, ["--plant-bug", "--runs", "50"])
    assert buggy.returncode == 1, f"planted bug did not fail:\n{buggy.stdout}\n{buggy.stderr}"
    combined = f"{buggy.stdout}\n{buggy.stderr}"
    assert "stock-conserved" in combined, f"missing stock-conserved failure:\n{combined}"

    match = TOKEN_RE.search(combined)
    assert match is not None, f"missing tpbt1_ replay token:\n{combined}"
    token = match.group(0)

    replay = _run_tear(
        tear_bin,
        ["--plant-bug", "--replay", token, "--twice"],
    )
    assert replay.returncode == 1, (
        f"replay --twice did not fail:\n{replay.stdout}\n{replay.stderr}"
    )
    replay_output = f"{replay.stdout}\n{replay.stderr}"
    assert "reproduced the failure" in replay_output
    assert "stock-conserved" in replay_output

    replay_json = _run_tear(
        tear_bin,
        ["--plant-bug", "--replay", token, "--twice", "--json"],
    )
    assert replay_json.returncode == 1, (
        f"replay --twice --json failed:\n{replay_json.stdout}\n{replay_json.stderr}"
    )
    report = json.loads(replay_json.stdout)
    assert report["testId"] == "reservations"
    assert report["replays"] == 2
    assert report["identical"] is True
    assert report["reproducedFailure"] is True
    assert report["divergence"] is None
    assert report["failure"]["kind"]["name"] == "stock-conserved"
