from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from tear_pbt._core import (
    MASK64,
    TAG_RUN_INDEX,
    derive_subseed,
    token_decode,
    token_encode,
)
from tear_pbt.gen.core import Gen
from tear_pbt.source import ChoiceSource, DataTooLarge, FilterRejected, same_choices

T = TypeVar("T")


class SampleError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Sample(Generic[T]):
    value: T
    token: str
    labels: list[str]


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > MASK64:
        raise ValueError(f"sample seed must be an integer in [0, 2^64 - 1], got {seed!r}")
    return seed


def _check_count(count: int) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"sample count must be a non-negative integer, got {count!r}")
    return count


def sample(g: Gen[T], seed: int, count: int = 10) -> list[Sample[T]]:
    master = _check_seed(seed)
    target = _check_count(count)
    out: list[Sample[T]] = []
    max_attempts = target * 10
    attempt = 0
    while len(out) < target:
        if attempt >= max_attempts:
            raise SampleError(
                f"sample drew only {len(out)} of {target} values in {max_attempts} attempts "
                f"(the generator's filters reject too much)"
            )
        trial_seed = derive_subseed(master, attempt, TAG_RUN_INDEX)
        attempt += 1
        src = ChoiceSource.for_exploration(trial_seed)
        try:
            value = g.draw_arg(src)
        except FilterRejected:
            continue
        except DataTooLarge as exc:
            raise SampleError("a sampled value exceeded the tape atom or span limit") from exc
        labels = list(dict.fromkeys(src.labels))
        token = token_encode(trial_seed, src.words(), src.spans())
        out.append(Sample(value=value, token=token, labels=labels))
    return out


def regenerate(g: Gen[T], token: str) -> T:
    dec = token_decode(token)
    expected_words = dec.tape.words()
    src = ChoiceSource.for_replay(expected_words)
    try:
        value = g.draw_arg(src)
    except FilterRejected as exc:
        raise SampleError(
            "token does not match this generator (a filter rejected the replayed value)"
        ) from exc
    except DataTooLarge as exc:
        raise SampleError("a sampled value exceeded the tape atom or span limit") from exc
    if not same_choices(expected_words, src.words()):
        raise SampleError("token does not match this generator (it reads different choices)")
    return value


__all__ = ["Sample", "SampleError", "regenerate", "sample"]
