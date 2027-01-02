"""Structured test failures, host errors, and assertion helpers for tear_host."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, NoReturn

from .json_codec import JsonValue, encode_json, normalize_app_json
from .wire import ErrorKind, FailureWire, ReplyError


def _require_non_empty_name(name: str, context: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{context} needs a non-empty name")
    return name


def json_equal(left: JsonValue, right: JsonValue) -> bool:
    """Compare two normalized JSON values without Python's bool/int coercion."""
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k]) for k in left)
    return False


def matches_pattern(observed: JsonValue, pattern: JsonValue) -> bool:
    """Match `observed` against `pattern` (objects check listed keys; arrays match by index)."""
    if isinstance(pattern, dict):
        if not isinstance(observed, dict):
            return False
        for key, expected_val in pattern.items():
            if key not in observed:
                return False
            if not matches_pattern(observed[key], expected_val):
                return False
        return True
    if isinstance(pattern, list):
        if not isinstance(observed, list) or len(observed) != len(pattern):
            return False
        return all(
            matches_pattern(obs, pat)
            for obs, pat in zip(observed, pattern, strict=True)
        )
    return json_equal(observed, pattern)


def _format_failure(failure: FailureWire) -> str:
    if failure.name and failure.message:
        if failure.message == failure.name:
            return failure.name
        return f"{failure.name}: {failure.message}"
    if failure.name:
        return failure.name
    return failure.message


class TestFailure(AssertionError):
    """A structured assertion failure or known bug reported on the wire as `assert`."""

    __test__: ClassVar[bool] = False

    def __init__(self, failure: FailureWire) -> None:
        self.failure: FailureWire = failure
        super().__init__(_format_failure(failure))

    @property
    def name(self) -> str | None:
        return self.failure.name

    @property
    def message(self) -> str:
        return self.failure.message

    def to_reply_error(
        self, *, stack: str | None = None, phase: str | None = None
    ) -> ReplyError:
        return ReplyError(
            kind=ErrorKind.ASSERT,
            message=_format_failure(self.failure),
            stack=stack,
            phase=phase,
            failure=self.failure,
        )

    @classmethod
    def assert_(cls, name: str, message: str | None = None) -> TestFailure:
        """Create a named assertion failure."""
        checked = _require_non_empty_name(name, "TestFailure.assert_")
        return cls(
            FailureWire(
                name=checked,
                message=checked if message is None else message,
            )
        )

    @classmethod
    def fail(cls, name: str, message: str | None = None) -> TestFailure:
        """Alias for `TestFailure.assert_`."""
        return cls.assert_(name, message)

    @classmethod
    def mismatch(
        cls,
        name: str,
        expected: Any,
        observed: Any,
        message: str | None = None,
    ) -> TestFailure:
        """Create a value mismatch failure carrying normalized JSON expected/observed."""
        checked = _require_non_empty_name(name, "TestFailure.mismatch")
        norm_expected = normalize_app_json(expected)
        norm_observed = normalize_app_json(observed)
        if message is None:
            msg = f"{encode_json(norm_observed)} != {encode_json(norm_expected)}"
        else:
            msg = message
        return cls(
            FailureWire(
                name=checked,
                message=msg,
                expected=norm_expected,
                observed=norm_observed,
            )
        )

    @classmethod
    def known_bug(cls, name: str, *, issue: str | None = None) -> TestFailure:
        """Create a known-bug failure; an empty issue string is normalized to None."""
        checked = _require_non_empty_name(name, "TestFailure.known_bug")
        resolved_issue = issue if (issue is not None and issue != "") else None
        return cls(
            FailureWire(
                name=checked,
                message=f"known bug: {checked}",
                known_bug=True,
                issue=resolved_issue,
            )
        )

    @classmethod
    def pattern(
        cls,
        name: str,
        pattern: Any,
        observed: Any,
        message: str | None = None,
    ) -> TestFailure:
        """Create a pattern-match failure carrying normalized JSON pattern/observed."""
        checked = _require_non_empty_name(name, "TestFailure.pattern")
        norm_pattern = normalize_app_json(pattern)
        norm_observed = normalize_app_json(observed)
        if message is None:
            msg = (
                f"observed {encode_json(norm_observed)} "
                f"does not match pattern {encode_json(norm_pattern)}"
            )
        else:
            msg = message
        return cls(
            FailureWire(
                name=checked,
                message=msg,
                pattern=norm_pattern,
                observed=norm_observed,
            )
        )


class HostError(RuntimeError):
    """A host-level error with an explicit protocol v4 `ErrorKind`."""

    def __init__(self, message: str, kind: ErrorKind = ErrorKind.DEFECT) -> None:
        self.kind: ErrorKind = kind
        self.message: str = message
        super().__init__(message)

    @classmethod
    def defect(cls, message: str) -> HostError:
        return cls(message, ErrorKind.DEFECT)

    @classmethod
    def no_quiet(cls, message: str) -> HostError:
        return cls(message, ErrorKind.NO_QUIET)

    @classmethod
    def unhooked_time(cls, message: str) -> HostError:
        return cls(message, ErrorKind.UNHOOKED_TIME)

    @classmethod
    def unhooked_traffic(cls, message: str) -> HostError:
        return cls(message, ErrorKind.UNHOOKED_TRAFFIC)

    @classmethod
    def protocol(cls, message: str) -> HostError:
        return cls(message, ErrorKind.PROTOCOL)

    @classmethod
    def unknown_node(cls, message: str) -> HostError:
        return cls(message, ErrorKind.UNKNOWN_NODE)

    @classmethod
    def settle_did_work(cls, message: str) -> HostError:
        return cls(message, ErrorKind.SETTLE_DID_WORK)


class Expectation:
    """Fluent assertion target created by `expect(observed, name)`."""

    __slots__ = ("observed", "name")

    def __init__(self, observed: Any, name: str) -> None:
        self.observed: Any = observed
        self.name: str = _require_non_empty_name(name, "expect")

    def to_equal(self, expected: Any, message: str | None = None) -> None:
        """Assert that `observed` equals `expected` as strict protocol JSON."""
        expect_eq(self.name, self.observed, expected, message=message)

    def to_match(self, pattern: Any, message: str | None = None) -> None:
        """Assert that `observed` matches JSON `pattern`."""
        norm_observed = normalize_app_json(self.observed)
        norm_pattern = normalize_app_json(pattern)
        if not matches_pattern(norm_observed, norm_pattern):
            raise TestFailure.pattern(
                self.name, norm_pattern, norm_observed, message=message
            )


def expect_eq(
    name: str,
    observed: Any,
    expected: Any,
    message: str | None = None,
) -> None:
    """Compare `observed` and `expected` as normalized JSON; raise `TestFailure.mismatch` if different."""
    checked = _require_non_empty_name(name, "expect_eq")
    norm_observed = normalize_app_json(observed)
    norm_expected = normalize_app_json(expected)
    if not json_equal(norm_observed, norm_expected):
        raise TestFailure.mismatch(
            checked, norm_expected, norm_observed, message=message
        )


def expect(observed: Any, name: str) -> Expectation:
    """Create an `Expectation` for `observed` under assertion identity `name`."""
    return Expectation(observed, name)


def assert_that(cond: bool, name: str, message: str | None = None) -> None:
    """Raise `TestFailure.assert_(name, message)` when `cond` is falsy."""
    checked = _require_non_empty_name(name, "assert_that")
    if not cond:
        raise TestFailure.assert_(checked, message)


def known_bug(name: str, *, issue: str | None = None) -> NoReturn:
    """Raise `TestFailure.known_bug(name, issue=issue)`."""
    raise TestFailure.known_bug(name, issue=issue)


def is_masked_error(exc: BaseException) -> bool:
    """Return True when `exc` is a known-bug `TestFailure` that may be masked."""
    return isinstance(exc, TestFailure) and exc.failure.known_bug


def pick_primary_error(errors: Sequence[BaseException]) -> BaseException | None:
    """Choose one error to report: first unmasked error, else first masked error."""
    for exc in errors:
        if not is_masked_error(exc):
            return exc
    return errors[0] if errors else None


__all__ = [
    "Expectation",
    "HostError",
    "TestFailure",
    "assert_that",
    "expect",
    "expect_eq",
    "is_masked_error",
    "json_equal",
    "known_bug",
    "matches_pattern",
    "pick_primary_error",
]
