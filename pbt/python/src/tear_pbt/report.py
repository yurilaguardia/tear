from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
import json
import math
import re
import sys
from typing import Any, Literal

from ._core import (
    CoverageEntry as CoverageResult,
    FailureOrigin,
    StatisticsEntry,
    TargetBest,
)
from .settings import DEFAULT_MAX_VALUE_CHARS

_SAFE_POSIX_ENV_VALUE = re.compile(r"^[A-Za-z0-9_@%+=:,./-]+$")
_POWERSHELL_QUOTES = re.compile(r"['\u2018-\u201B]")


def quote_powershell_string(value: str) -> str:
    return "'" + _POWERSHELL_QUOTES.sub(lambda m: m.group(0) * 2, value) + "'"


def shell_quote(value: str, platform: str | None = None) -> str:
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        if value == "--%":
            return "@('--%')"
        return quote_powershell_string(value)
    return "'" + value.replace("'", "'\\''") + "'"


def format_env_command(
    name: str,
    value: str,
    command: str,
    platform: str | None = None,
) -> str:
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        return f"$env:{name}={quote_powershell_string(value)}; {command}"
    formatted = (
        value if _SAFE_POSIX_ENV_VALUE.match(value) else shell_quote(value, plat)
    )
    return f"{name}={formatted} {command}"


def _format_escaped_string(s: str) -> str:
    out: list[str] = ["'"]
    for ch in s:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "'":
            out.append("\\'")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif (
            code < 0x20
            or (0x7F <= code <= 0x9F)
            or (0x200B <= code <= 0x200F)
            or (0x2028 <= code <= 0x202F)
            or (0xD800 <= code <= 0xDFFF)
            or code == 0xFEFF
            or code >= 0xFFF0
        ):
            if code <= 0xFFFF:
                out.append(f"\\u{code:04X}")
            else:
                out.append(f"\\U{code:08X}")
        else:
            out.append(ch)
    out.append("'")
    return "".join(out)


def truncate_value_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    rest = len(text) - max_chars
    suffix = "character" if rest == 1 else "characters"
    return f"{text[:max_chars]}… ({rest} more {suffix})"


def format_value(val: Any, _ancestors: set[int] | None = None) -> str:
    if val is None:
        return "None"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if val == 0.0 and math.copysign(1.0, val) < 0:
            return "-0.0"
        return repr(val)
    if isinstance(val, str):
        return _format_escaped_string(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return repr(bytes(val))

    if _ancestors is None:
        _ancestors = set()
    obj_id = id(val)

    if isinstance(val, list):
        if obj_id in _ancestors:
            return "[Circular]"
        _ancestors.add(obj_id)
        try:
            return "[" + ", ".join(format_value(x, _ancestors) for x in val) + "]"
        finally:
            _ancestors.remove(obj_id)

    if isinstance(val, tuple):
        if obj_id in _ancestors:
            return "[Circular]"
        _ancestors.add(obj_id)
        try:
            if len(val) == 1:
                return f"({format_value(val[0], _ancestors)},)"
            return "(" + ", ".join(format_value(x, _ancestors) for x in val) + ")"
        finally:
            _ancestors.remove(obj_id)

    if isinstance(val, (set, frozenset)):
        if obj_id in _ancestors:
            return "[Circular]"
        _ancestors.add(obj_id)
        try:
            if not val:
                return "set()" if isinstance(val, set) else "frozenset()"
            inner = ", ".join(format_value(x, _ancestors) for x in val)
            return f"{{{inner}}}" if isinstance(val, set) else f"frozenset({{{inner}}})"
        finally:
            _ancestors.remove(obj_id)

    if isinstance(val, dict):
        if obj_id in _ancestors:
            return "[Circular]"
        _ancestors.add(obj_id)
        try:
            if not val:
                return "{}"
            pairs = ", ".join(
                f"{format_value(k, _ancestors)}: {format_value(v, _ancestors)}"
                for k, v in val.items()
            )
            return "{" + pairs + "}"
        finally:
            _ancestors.remove(obj_id)

    if is_dataclass(val) and not isinstance(val, type):
        if obj_id in _ancestors:
            return "[Circular]"
        _ancestors.add(obj_id)
        try:
            cls_name = type(val).__name__
            parts = ", ".join(
                f"{f.name}={format_value(getattr(val, f.name), _ancestors)}"
                for f in dataclass_fields(val)
            )
            return f"{cls_name}({parts})"
        finally:
            _ancestors.remove(obj_id)

    try:
        return repr(val)
    except Exception:
        return "[unprintable]"


@dataclass(frozen=True)
class FailureSummary:
    verdict: str
    message: str
    counterexample: str | None
    args: tuple[Any, ...] | None
    token: str | None


@dataclass(frozen=True)
class RunReport:
    status: Literal["passed", "failed"]
    seed: int
    runs: int
    rejected: int
    statistics: tuple[StatisticsEntry, ...]
    targets: tuple[TargetBest, ...]
    coverage: tuple[CoverageResult, ...]
    never_hit: tuple[str, ...]
    failure: FailureSummary | None


PropertyReport = RunReport


@dataclass(frozen=True)
class SecondaryFailureSummary:
    origin: FailureOrigin
    minimal_args: tuple[Any, ...]
    token: str
    error_message: str | None = None


@dataclass(frozen=True)
class FailureReportDetails:
    test_name: str
    property_id: str
    property_title: str
    verdict_label: str
    seed: int
    test_command: str
    initial_atoms: int | None = None
    minimal_atoms: int | None = None
    shrink_trials: int | None = None
    shrink_elapsed_sec: float | None = None
    minimal_args: tuple[Any, ...] | None = None
    failure_cause_message: str | None = None
    secondary_failures: tuple[SecondaryFailureSummary, ...] = ()
    saved_path: str | None = None
    token: str | None = None
    statistics_table: str | None = None
    max_value_chars: int = DEFAULT_MAX_VALUE_CHARS


def format_failure_report_for_platform(
    d: FailureReportDetails, platform: str
) -> str:
    lines: list[str] = []
    limit = d.max_value_chars

    def show(v: Any) -> str:
        return truncate_value_text(format_value(v), limit)

    lines.append(
        f"✗ {d.test_name} › {d.property_id} {json.dumps(d.property_title, ensure_ascii=False)}"
    )

    summary_line = f"  Verdict: {d.verdict_label} (seed: {d.seed})"
    if (
        d.initial_atoms is not None
        and d.minimal_atoms is not None
        and d.shrink_trials is not None
    ):
        sec_str = f"{(d.shrink_elapsed_sec or 0.0):.2f}"
        summary_line += (
            f" — shrunk from {d.initial_atoms} atoms to {d.minimal_atoms} atoms"
            f" in {d.shrink_trials} trials ({sec_str}s)"
        )
    lines.append(summary_line)

    if d.failure_cause_message:
        first_line = d.failure_cause_message.split("\n", 1)[0]
        lines.append(f"  Error:   {first_line}")

    if d.minimal_args:
        lines.append("")
        lines.append("  Minimal counterexample:")
        if len(d.minimal_args) == 1:
            lines.append("    " + show(d.minimal_args[0]))
        else:
            for i, arg in enumerate(d.minimal_args):
                lines.append(f"    arg[{i}]: {show(arg)}")

    if d.secondary_failures:
        lines.append("")
        lines.append("  Other failures discovered while shrinking:")
        for sec in d.secondary_failures:
            if len(sec.minimal_args) == 1:
                val_str = show(sec.minimal_args[0])
            else:
                val_str = truncate_value_text(
                    "[" + ", ".join(format_value(x) for x in sec.minimal_args) + "]",
                    limit,
                )
            lines.append(
                f"    - [{sec.origin.property}/{sec.origin.operator} ({sec.origin.verdict})]"
                f" minimal: {val_str}  token: {sec.token}"
            )

    if d.statistics_table:
        lines.append("")
        for st_line in d.statistics_table.split("\n"):
            lines.append("  " + st_line)

    lines.append("")
    if d.saved_path:
        lines.append(f"  Saved to: {d.saved_path}")

    if d.token:
        cmd = (
            format_env_command("PBT_REPLAY", d.token, d.test_command, platform)
            if platform == "win32"
            else f"PBT_REPLAY={d.token} {d.test_command}"
        )
        lines.append(f"  Replay natively:  {cmd}")
    else:
        cmd = (
            format_env_command("PBT_SEED", str(d.seed), d.test_command, platform)
            if platform == "win32"
            else f"PBT_SEED={d.seed} {d.test_command}"
        )
        lines.append(f"  Replay seed:      {cmd}")

    return "\n".join(lines)


def format_failure_report(d: FailureReportDetails) -> str:
    return format_failure_report_for_platform(d, sys.platform)


class UsageError(ValueError):
    pass


class TaggedPropertyFailure(AssertionError):
    def __init__(
        self,
        message: str,
        failure_origin: dict[str, str] | FailureOrigin | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_origin = failure_origin


class PropertyError(AssertionError):
    def __init__(self, details: FailureReportDetails) -> None:
        super().__init__(format_failure_report(details))
        self.details = details
        self.token = details.token
        self.report: RunReport | None = None

    @property
    def property_report(self) -> RunReport | None:
        return self.report


class PropertyFailureError(PropertyError):
    def __init__(
        self,
        origin: FailureOrigin,
        details: FailureReportDetails,
    ) -> None:
        super().__init__(details)
        self.origin = origin
        self.minimal_args: tuple[Any, ...] = (
            details.minimal_args if details.minimal_args is not None else ()
        )


class HealthCheckError(PropertyError):
    def __init__(self, code: str, details: FailureReportDetails) -> None:
        super().__init__(details)
        self.code = code


def failure_summary(err: PropertyError) -> FailureSummary:
    d = err.details
    args = d.minimal_args
    counterexample = (
        None if args is None else ", ".join(format_value(a) for a in args)
    )
    return FailureSummary(
        verdict=d.verdict_label,
        message=d.failure_cause_message or "",
        counterexample=counterexample,
        args=args,
        token=d.token,
    )
