"""Tests for `tear_host.failure` (`TestFailure`, `HostError`, assertion helpers)."""

from __future__ import annotations

import pytest

from tear_host import (
    UNSET,
    ErrorKind,
    HostError,
    TestFailure,
    assert_that,
    expect,
    expect_eq,
    json_equal,
    known_bug,
    matches_pattern,
)


def test_test_failure_constructors_and_wire_shape() -> None:
    err = TestFailure.assert_("balance-nonneg", "balance dropped below 0")
    assert isinstance(err, AssertionError)
    assert err.name == "balance-nonneg"
    assert err.message == "balance dropped below 0"
    assert err.failure.expected is UNSET
    assert err.failure.observed is UNSET
    assert err.failure.pattern is UNSET
    assert err.failure.known_bug is False
    assert err.failure.issue is None

    alias = TestFailure.fail("empty-msg")
    assert alias.name == "empty-msg"
    assert alias.message == "empty-msg"

    mismatch = TestFailure.mismatch("total", {"n": 3}, {"n": 2})
    assert mismatch.failure.name == "total"
    assert mismatch.failure.expected == {"n": 3}
    assert mismatch.failure.observed == {"n": 2}
    assert mismatch.failure.message == '{"n":2} != {"n":3}'

    mismatch_custom = TestFailure.mismatch("total", 3, 2, message="custom diff")
    assert mismatch_custom.failure.message == "custom diff"

    kb = TestFailure.known_bug("race-42", issue="ISSUE-42")
    assert kb.failure.known_bug is True
    assert kb.failure.issue == "ISSUE-42"
    assert kb.failure.message == "known bug: race-42"

    kb_empty_issue = TestFailure.known_bug("race-42", issue="")
    assert kb_empty_issue.failure.issue is None

    pat = TestFailure.pattern("shape", {"ok": True}, {"ok": False, "x": 1})
    assert pat.failure.pattern == {"ok": True}
    assert pat.failure.observed == {"ok": False, "x": 1}
    assert "does not match pattern" in pat.failure.message

    reply_err = mismatch.to_reply_error(stack="trace", phase="check")
    assert reply_err.kind is ErrorKind.ASSERT
    assert reply_err.failure == mismatch.failure
    assert reply_err.stack == "trace"
    assert reply_err.phase == "check"


def test_host_error_convenience_constructors() -> None:
    assert HostError("oops").kind is ErrorKind.DEFECT
    assert HostError.defect("d").kind is ErrorKind.DEFECT
    assert HostError.no_quiet("nq").kind is ErrorKind.NO_QUIET
    assert HostError.unhooked_time("ut").kind is ErrorKind.UNHOOKED_TIME
    assert HostError.unhooked_traffic("uf").kind is ErrorKind.UNHOOKED_TRAFFIC
    assert HostError.protocol("p").kind is ErrorKind.PROTOCOL
    assert HostError.unknown_node("u").kind is ErrorKind.UNKNOWN_NODE
    assert HostError.settle_did_work("s").kind is ErrorKind.SETTLE_DID_WORK


def test_json_equality_distinguishes_bool_from_int() -> None:
    assert json_equal(True, True)
    assert json_equal(1, 1)
    assert json_equal(1, 1.0)
    assert not json_equal(True, 1)
    assert not json_equal(False, 0)
    assert not json_equal([True], [1])
    assert not json_equal({"a": False}, {"a": 0})


def test_assertion_helpers() -> None:
    expect_eq("ok", {"a": 1, "b": -0.0}, {"a": 1, "b": 0.0})
    expect({"ok": True, "extra": 123}, "reply").to_equal({"ok": True, "extra": 123})
    expect({"ok": True, "extra": 123}, "reply").to_match({"ok": True})
    assert_that(True, "always")

    with pytest.raises(TestFailure) as exc_info:
        expect_eq("bool-vs-int", True, 1)
    assert exc_info.value.name == "bool-vs-int"
    assert exc_info.value.failure.observed is True
    assert exc_info.value.failure.expected == 1

    with pytest.raises(TestFailure) as exc_info:
        expect({"ok": False}, "reply-shape").to_match({"ok": True})
    assert exc_info.value.name == "reply-shape"
    assert exc_info.value.failure.pattern == {"ok": True}

    with pytest.raises(TestFailure) as exc_info:
        assert_that(False, "nonneg", "count was -1")
    assert exc_info.value.name == "nonneg"
    assert exc_info.value.message == "count was -1"

    with pytest.raises(TestFailure) as exc_info:
        known_bug("bug-7", issue="GH-7")
    assert exc_info.value.failure.known_bug is True
    assert exc_info.value.failure.issue == "GH-7"

    with pytest.raises(ValueError, match="non-empty name"):
        TestFailure.assert_("")
    with pytest.raises(ValueError, match="non-empty name"):
        expect(1, "")
    with pytest.raises(ValueError, match="non-empty name"):
        assert_that(True, "")


def test_matches_pattern_nested() -> None:
    assert matches_pattern({"a": [1, {"b": 2, "c": 3}], "d": 4}, {"a": [1, {"b": 2}]})
    assert not matches_pattern({"a": [1, {"b": 9}]}, {"a": [1, {"b": 2}]})
    assert not matches_pattern({"a": [1]}, {"a": [1, 2]})
