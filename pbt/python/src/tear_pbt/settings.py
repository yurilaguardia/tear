from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
import re
from typing import Any

from ._core import (
    HEALTH_CHECKS as HEALTH_CHECK_CODES,
    MASK64,
    ProfileConfig,
)

U32_MAX = 0xFFFFFFFF
DEFAULT_MAX_VALUE_CHARS = 10_000

SUPPRESSIBLE_HEALTH_CHECK_CODES: frozenset[str] = frozenset(
    {
        "FilterTooMuch",
        "DataTooLarge",
        "TooSlow",
    }
)

_SEED_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|[0-9]+)$")
_DECIMAL_RE = re.compile(r"^[0-9]+$")


class _UnsetType:
    pass


UNSET = _UnsetType()


BUILTIN_PROFILES: dict[str, ProfileConfig] = {
    "pr": ProfileConfig(
        name="pr",
        max_runs=100,
        target_steps=50,
        max_shrink_trials=1000,
        max_shrink_stalls=200,
        slow_case_ms=2000,
        total_generation_timeout_ms=30000,
    ),
    "nightly": ProfileConfig(
        name="nightly",
        max_runs=1000,
        target_steps=250,
        max_shrink_trials=5000,
        max_shrink_stalls=500,
        slow_case_ms=10000,
        total_generation_timeout_ms=None,
    ),
    "replay": ProfileConfig(
        name="replay",
        max_runs=1,
        target_steps=0,
        max_shrink_trials=0,
        max_shrink_stalls=0,
        slow_case_ms=None,
        total_generation_timeout_ms=None,
    ),
}

_CUSTOM_PROFILES: dict[str, ProfileConfig] = {}


def register_profile(
    name: str,
    *,
    base: str = "pr",
    max_runs: int | _UnsetType = UNSET,
    target_steps: int | _UnsetType = UNSET,
    max_shrink_trials: int | _UnsetType = UNSET,
    max_shrink_stalls: int | _UnsetType = UNSET,
    slow_case_ms: int | float | None | _UnsetType = UNSET,
    total_generation_timeout_ms: int | float | None | _UnsetType = UNSET,
) -> ProfileConfig:
    if base not in BUILTIN_PROFILES:
        raise ValueError(
            f"Unknown base PBT profile '{base}'. Expected 'pr', 'nightly', or 'replay'."
        )
    base_cfg = BUILTIN_PROFILES[base]
    cfg = ProfileConfig(
        name=name,
        max_runs=base_cfg.max_runs if isinstance(max_runs, _UnsetType) else max_runs,
        target_steps=base_cfg.target_steps
        if isinstance(target_steps, _UnsetType)
        else target_steps,
        max_shrink_trials=base_cfg.max_shrink_trials
        if isinstance(max_shrink_trials, _UnsetType)
        else max_shrink_trials,
        max_shrink_stalls=base_cfg.max_shrink_stalls
        if isinstance(max_shrink_stalls, _UnsetType)
        else max_shrink_stalls,
        slow_case_ms=base_cfg.slow_case_ms
        if isinstance(slow_case_ms, _UnsetType)
        else _limit_to_int_or_none("slow_case_ms", slow_case_ms),
        total_generation_timeout_ms=base_cfg.total_generation_timeout_ms
        if isinstance(total_generation_timeout_ms, _UnsetType)
        else _limit_to_int_or_none(
            "total_generation_timeout_ms", total_generation_timeout_ms
        ),
    )
    _CUSTOM_PROFILES[name] = cfg
    return cfg


def get_profile_config(name: str) -> ProfileConfig:
    if name in BUILTIN_PROFILES:
        return BUILTIN_PROFILES[name]
    if name in _CUSTOM_PROFILES:
        return _CUSTOM_PROFILES[name]
    raise ValueError(
        f"Unknown PBT profile '{name}'. Expected 'pr', 'nightly', 'replay', or a registered custom profile."
    )


def parse_seed_string(raw: str) -> int:
    trimmed = raw.strip()
    if not _SEED_RE.match(trimmed):
        raise ValueError(
            f"Invalid PBT_SEED '{raw}': expected unsigned 64-bit decimal or 0x hex integer"
        )
    val = int(trimmed, 16) if trimmed.startswith(("0x", "0X")) else int(trimmed, 10)
    if val < 0 or val > MASK64:
        raise ValueError(f"PBT_SEED out of u64 range [0, 2^64 - 1]: {raw}")
    return val


def parse_max_runs_env(raw: str | None) -> int | None:
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    if not _DECIMAL_RE.match(trimmed):
        raise ValueError(
            f"Invalid PBT_MAX_RUNS '{raw}': expected a positive decimal integer"
        )
    n = int(trimmed, 10)
    if n < 1 or n > U32_MAX:
        raise ValueError(
            f"Invalid PBT_MAX_RUNS '{raw}': expected a positive decimal integer"
        )
    return n


def parse_max_value_chars(raw: str | None) -> int | None:
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    if not _DECIMAL_RE.match(trimmed):
        raise ValueError(
            f"Invalid PBT_MAX_VALUE_CHARS '{raw}': expected a non-negative decimal integer (0 = no limit)"
        )
    return int(trimmed, 10)


def random_seed64() -> int:
    return int.from_bytes(os.urandom(8), "big")


def normalize_identity_file(file: str) -> str:
    out = file.replace("\\", "/")
    if os.path.isabs(file):
        try:
            rel = os.path.relpath(file, os.getcwd()).replace("\\", "/")
        except ValueError:
            rel = ""
        if rel and not rel.startswith("..") and not os.path.isabs(rel):
            out = rel
        else:
            out = os.path.basename(file)
    while out.startswith("./"):
        out = out[2:]
    return out


def _check_count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > U32_MAX:
        raise ValueError(f"{name} must be an integer in [0, {U32_MAX}], got {value!r}")
    return value


def _check_max_value_chars(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"Invalid max_value_chars '{value}': expected a non-negative integer (0 = no limit)"
        )
    return value


def _limit_to_int_or_none(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"{name} must be None or a non-negative number of milliseconds, got {value!r}"
        )
    return int(math.floor(value))


def _check_seed_u64(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MASK64:
        raise ValueError(f"seed must be an integer in [0, 2^64 - 1], got {value!r}")
    return value


def validate_coverage(
    cover: Mapping[str, int | float] | Sequence[tuple[str, int | float]] | None,
) -> list[tuple[str, float]]:
    if cover is None:
        return []
    items = cover.items() if isinstance(cover, Mapping) else cover
    out: list[tuple[str, float]] = []
    for label, pct in items:
        if (
            isinstance(pct, bool)
            or not isinstance(pct, (int, float))
            or not math.isfinite(pct)
            or pct < 0
            or pct > 100
        ):
            raise ValueError(
                f"cover({label!r}) needs a percentage in [0, 100], got {pct!r}"
            )
        out.append((label, float(pct)))
    return out


@dataclass(frozen=True)
class PropertyOptions:
    name: str | None = None
    test_id: str | None = None
    test_file: str | None = None
    property_id: str | None = None
    title: str | None = None
    profile: str | None = None
    seed: int | None = None
    replay: str | None = None
    max_runs: int | None = None
    target_steps: int | None = None
    max_shrink_trials: int | None = None
    max_shrink_stalls: int | None = None
    slow_case_ms: int | float | None | _UnsetType = UNSET
    failure_dir: str | None = None
    show_stats: bool | None = None
    suppress_health_checks: tuple[str, ...] | None = None
    test_command: str | None = None
    cover: dict[str, float] | None = None
    max_value_chars: int | None = None
    env: Mapping[str, str | None] | None = None


@dataclass(frozen=True)
class ResolvedRunConfig:
    test_name: str
    test_id: str
    test_file: str | None
    property_id: str
    property_title: str
    profile_name: str
    max_runs: int
    target_steps: int
    max_shrink_trials: int
    max_shrink_stalls: int
    slow_case_ms: int | None
    total_generation_timeout_ms: int | None
    seed: int
    replay_token: str | None
    replay_from_env: bool
    failure_dir: str | None
    env_failure_dir: str | None
    show_stats: bool
    suppressed_checks: frozenset[str]
    test_command: str
    max_value_chars: int


def merge_options(base: PropertyOptions, override: PropertyOptions) -> PropertyOptions:
    merged_cover: dict[str, float] | None
    if base.cover is not None or override.cover is not None:
        merged_cover = {}
        if base.cover is not None:
            merged_cover.update(base.cover)
        if override.cover is not None:
            merged_cover.update(override.cover)
    else:
        merged_cover = None
    return PropertyOptions(
        name=override.name if override.name is not None else base.name,
        test_id=override.test_id if override.test_id is not None else base.test_id,
        test_file=override.test_file if override.test_file is not None else base.test_file,
        property_id=override.property_id
        if override.property_id is not None
        else base.property_id,
        title=override.title if override.title is not None else base.title,
        profile=override.profile if override.profile is not None else base.profile,
        seed=override.seed if override.seed is not None else base.seed,
        replay=override.replay if override.replay is not None else base.replay,
        max_runs=override.max_runs if override.max_runs is not None else base.max_runs,
        target_steps=override.target_steps
        if override.target_steps is not None
        else base.target_steps,
        max_shrink_trials=override.max_shrink_trials
        if override.max_shrink_trials is not None
        else base.max_shrink_trials,
        max_shrink_stalls=override.max_shrink_stalls
        if override.max_shrink_stalls is not None
        else base.max_shrink_stalls,
        slow_case_ms=override.slow_case_ms
        if not isinstance(override.slow_case_ms, _UnsetType)
        else base.slow_case_ms,
        failure_dir=override.failure_dir
        if override.failure_dir is not None
        else base.failure_dir,
        show_stats=override.show_stats
        if override.show_stats is not None
        else base.show_stats,
        suppress_health_checks=override.suppress_health_checks
        if override.suppress_health_checks is not None
        else base.suppress_health_checks,
        test_command=override.test_command
        if override.test_command is not None
        else base.test_command,
        cover=merged_cover,
        max_value_chars=override.max_value_chars
        if override.max_value_chars is not None
        else base.max_value_chars,
        env=override.env if override.env is not None else base.env,
    )


def resolve_run_config(opts: PropertyOptions | None = None) -> ResolvedRunConfig:
    if opts is None:
        opts = PropertyOptions()

    env: Mapping[str, str | None] = os.environ if opts.env is None else opts.env

    def _env_str(key: str) -> str | None:
        raw = env.get(key)
        if raw is None:
            return None
        trimmed = raw.strip()
        return trimmed if trimmed else None

    env_profile = _env_str("PBT_PROFILE")
    env_replay = _env_str("PBT_REPLAY")
    env_seed = _env_str("PBT_SEED")
    env_failure_dir = _env_str("PBT_FAILURE_DIR")
    env_stats_raw = _env_str("PBT_STATS")
    env_stats = env_stats_raw is not None and (
        env_stats_raw == "1" or env_stats_raw.lower() == "true"
    )

    replay_token = env_replay if env_replay is not None else opts.replay
    profile_name = (
        "replay"
        if replay_token is not None
        else (env_profile if env_profile is not None else (opts.profile or "pr"))
    )
    if replay_token is None and profile_name == "replay":
        raise ValueError("profile 'replay' requires PBT_REPLAY=tpbt2_... to be set")
    base_profile = get_profile_config(profile_name)

    env_max_runs = (
        None if replay_token is not None else parse_max_runs_env(env.get("PBT_MAX_RUNS"))
    )
    if replay_token is not None:
        max_runs = 1
        target_steps = 0
        max_shrink_trials = 0
        max_shrink_stalls = 0
        slow_case_ms: int | float | None = None
    else:
        if env_max_runs is not None:
            max_runs = env_max_runs
        elif env_profile is not None:
            max_runs = base_profile.max_runs
        else:
            max_runs = opts.max_runs if opts.max_runs is not None else base_profile.max_runs

        target_steps = (
            base_profile.target_steps
            if env_profile is not None
            else (
                opts.target_steps
                if opts.target_steps is not None
                else base_profile.target_steps
            )
        )
        max_shrink_trials = (
            base_profile.max_shrink_trials
            if env_profile is not None
            else (
                opts.max_shrink_trials
                if opts.max_shrink_trials is not None
                else base_profile.max_shrink_trials
            )
        )
        max_shrink_stalls = (
            base_profile.max_shrink_stalls
            if env_profile is not None
            else (
                opts.max_shrink_stalls
                if opts.max_shrink_stalls is not None
                else base_profile.max_shrink_stalls
            )
        )
        slow_case_ms = (
            base_profile.slow_case_ms
            if env_profile is not None or isinstance(opts.slow_case_ms, _UnsetType)
            else opts.slow_case_ms
        )

    if replay_token is not None:
        seed = 0
    elif env_seed is not None:
        seed = parse_seed_string(env_seed)
    elif opts.seed is not None:
        seed = _check_seed_u64(opts.seed)
    else:
        seed = random_seed64()

    test_name = opts.name or opts.test_id or "property"
    test_id = opts.test_id or test_name
    property_id = opts.property_id or "default"
    property_title = opts.title or test_name
    test_command = opts.test_command or "pytest"

    suppressed: list[str] = []
    if opts.suppress_health_checks is not None:
        for code in opts.suppress_health_checks:
            if code not in HEALTH_CHECK_CODES:
                raise ValueError(
                    f"Unknown health check '{code}' in suppress_health_checks"
                )
            if code not in SUPPRESSIBLE_HEALTH_CHECK_CODES:
                raise ValueError(f"HealthCheck '{code}' cannot be suppressed")
            suppressed.append(code)

    option_max_value_chars = (
        None
        if opts.max_value_chars is None
        else _check_max_value_chars(opts.max_value_chars)
    )
    env_max_value_chars = parse_max_value_chars(env.get("PBT_MAX_VALUE_CHARS"))
    if env_max_value_chars is not None:
        max_value_chars = env_max_value_chars
    elif option_max_value_chars is not None:
        max_value_chars = option_max_value_chars
    else:
        max_value_chars = DEFAULT_MAX_VALUE_CHARS

    return ResolvedRunConfig(
        test_name=test_name,
        test_id=test_id,
        test_file=None if opts.test_file is None else normalize_identity_file(opts.test_file),
        property_id=property_id,
        property_title=property_title,
        profile_name=base_profile.name,
        max_runs=_check_count("max_runs", max_runs),
        target_steps=_check_count("target_steps", target_steps),
        max_shrink_trials=_check_count("max_shrink_trials", max_shrink_trials),
        max_shrink_stalls=_check_count("max_shrink_stalls", max_shrink_stalls),
        slow_case_ms=_limit_to_int_or_none("slow_case_ms", slow_case_ms),
        total_generation_timeout_ms=_limit_to_int_or_none(
            "total_generation_timeout_ms", base_profile.total_generation_timeout_ms
        ),
        seed=seed,
        replay_token=replay_token,
        replay_from_env=env_replay is not None,
        failure_dir=opts.failure_dir,
        env_failure_dir=env_failure_dir,
        show_stats=env_stats or bool(opts.show_stats),
        suppressed_checks=frozenset(suppressed),
        test_command=test_command,
        max_value_chars=max_value_chars,
    )
