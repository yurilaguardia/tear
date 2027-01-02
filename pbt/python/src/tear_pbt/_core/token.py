from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from .codec import Writer
from .lib import get_core
from .types import (
    TOKEN_PREFIX,
    TOKEN_PREFIX_V1,
    CoreError,
    DecodedToken,
    IdentityInput,
    PlainTape,
    Span,
    TokenDecodeError,
    TokenIdentity,
    assert_u64,
)


def token_encode(
    seed: int,
    tape: PlainTape | Sequence[int],
    spans: Sequence[Span] | None = None,
    identity: IdentityInput | None = None,
) -> str:
    assert_u64(seed, "seed")
    if identity is not None and len(identity.name) == 0:
        raise CoreError(
            "token_encode identity.name must not be empty; omit identity to encode an identity-less token"
        )
    if isinstance(tape, PlainTape):
        words = tape.words()
        span_list = tape.spans if spans is None else spans
    else:
        words = tape
        span_list = () if spans is None else spans

    w = Writer()
    w.u64(seed)
    w.str(identity.name if identity is not None else "")
    w.opt_str(identity.file if identity is not None else None)
    w.spans(span_list)

    core = get_core()
    msg = w.buffer()
    word_count = core.send(msg, words)
    core.check(core.raw.tear_pbt_token_encode(word_count, len(msg)))
    return core.receive()[1].str()


def token_decode(token: str) -> DecodedToken:
    if not isinstance(token, str) or not (token.startswith(TOKEN_PREFIX) or token.startswith(TOKEN_PREFIX_V1)):
        raise TokenDecodeError("Missing tpbt2_ or tpbt1_ prefix")

    w = Writer().str(token)
    core = get_core()
    msg = w.buffer()
    core.send(msg)
    status = core.check(core.raw.tear_pbt_token_decode(len(msg)))
    words, r = core.receive()
    if status != 0:
        raise TokenDecodeError(r.str())

    version_raw = r.u8()
    if version_raw not in (1, 2):
        raise CoreError(f"unexpected token version {version_raw}")
    version: Literal[1, 2] = 1 if version_raw == 1 else 2
    seed = r.u64()
    if r.bool():
        id_hex = r.raw_bytes().hex()
        identity: TokenIdentity | None = TokenIdentity(id=id_hex, name=r.str(), file=r.opt_str())
    else:
        identity = None
    spans = r.spans()
    reencoded = r.str()
    tape = PlainTape.from_words(words, spans)
    return DecodedToken(version=version, seed=seed, identity=identity, tape=tape, reencoded=reencoded)


def reencode_token(dec: DecodedToken) -> str:
    return dec.reencoded


def sanitize_test_id(test_id: str) -> str:
    if not isinstance(test_id, str):
        raise CoreError(f"test_id must be str, got {type(test_id).__name__}")
    w = Writer().str(test_id)
    core = get_core()
    msg = w.buffer()
    core.send(msg)
    core.check(core.raw.tear_pbt_sanitize_test_id(len(msg)))
    return core.receive()[1].str()
