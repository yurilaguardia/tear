from __future__ import annotations

from array import array
from collections.abc import Sequence
import ctypes
import os
from pathlib import Path
import struct
import sys
import threading

from .codec import Reader
from .types import ABI_VERSION, ERROR_STATUS, CoreError, assert_u32

_HEADER = struct.Struct("<II")
_EMPTY_WORDS: tuple[int, ...] = ()
_EMPTY_READER = Reader(b"")


def _host_lib_name() -> str:
    if sys.platform == "darwin":
        return "libtear_pbt_ffi.dylib"
    if sys.platform == "win32":
        return "tear_pbt_ffi.dll"
    return "libtear_pbt_ffi.so"


def _find_library() -> Path:
    override = os.environ.get("TEAR_PBT_CORE_LIB")
    if override:
        try:
            path = Path(override).resolve(strict=True)
        except OSError as exc:
            raise CoreError(f"TEAR_PBT_CORE_LIB points to a missing file: {override}") from exc
        if not path.is_file():
            raise CoreError(f"TEAR_PBT_CORE_LIB points to a missing file: {path}")
        return path

    lib_name = _host_lib_name()
    here = Path(__file__).resolve().parent
    packaged = here / lib_name
    if packaged.is_file():
        return packaged

    for ancestor in here.parents:
        if (ancestor / "crates" / "tear-pbt-ffi" / "Cargo.toml").is_file():
            target_root = Path(os.environ.get("CARGO_TARGET_DIR", str(ancestor / "target")))
            candidates = (
                target_root / "pbt-python-ffi" / "ffi" / lib_name,
                target_root / "ffi" / lib_name,
                target_root / "release" / lib_name,
                target_root / "debug" / lib_name,
            )
            for candidate in candidates:
                if candidate.is_file():
                    return candidate
            break

    raise CoreError(
        f"tear-pbt-core native library ({lib_name}) not found; "
        "build it with `python3 pbt/python/scripts/build_core.py` or set TEAR_PBT_CORE_LIB"
    )


def _bind_signatures(raw: ctypes.CDLL) -> None:
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    ptr = ctypes.c_void_p

    raw.tear_pbt_abi_version.argtypes = []
    raw.tear_pbt_abi_version.restype = u32

    raw.tear_pbt_scratch.argtypes = [u32]
    raw.tear_pbt_scratch.restype = ptr

    raw.tear_pbt_out_ptr.argtypes = []
    raw.tear_pbt_out_ptr.restype = ptr

    raw.tear_pbt_prng_fill.argtypes = [u64, u32]
    raw.tear_pbt_prng_fill.restype = u64

    raw.tear_pbt_prng_skip.argtypes = [u64, u64]
    raw.tear_pbt_prng_skip.restype = u64

    raw.tear_pbt_derive_subseed.argtypes = [u64, u64, u64]
    raw.tear_pbt_derive_subseed.restype = u64

    raw.tear_pbt_mix.argtypes = [u64]
    raw.tear_pbt_mix.restype = u64

    raw.tear_pbt_rank_of.argtypes = [u64, u64, u64]
    raw.tear_pbt_rank_of.restype = u64

    raw.tear_pbt_value_of_rank.argtypes = [u64, u64, u64]
    raw.tear_pbt_value_of_rank.restype = u64

    raw.tear_pbt_replay_clamp.argtypes = [u64, u64, u64, u64, u64]
    raw.tear_pbt_replay_clamp.restype = u64

    raw.tear_pbt_token_encode.argtypes = [u32, u32]
    raw.tear_pbt_token_encode.restype = u32

    raw.tear_pbt_token_decode.argtypes = [u32]
    raw.tear_pbt_token_decode.restype = u32

    raw.tear_pbt_sanitize_test_id.argtypes = [u32]
    raw.tear_pbt_sanitize_test_id.restype = u32

    raw.tear_pbt_run_new.argtypes = [u32]
    raw.tear_pbt_run_new.restype = u32

    raw.tear_pbt_run_free.argtypes = [u32]
    raw.tear_pbt_run_free.restype = None

    raw.tear_pbt_run_next.argtypes = [u32]
    raw.tear_pbt_run_next.restype = u32

    raw.tear_pbt_run_report.argtypes = [u32, u32, u32]
    raw.tear_pbt_run_report.restype = u32

    raw.tear_pbt_shrink_new.argtypes = [u32, u32]
    raw.tear_pbt_shrink_new.restype = u32

    raw.tear_pbt_shrink_next.argtypes = [u32]
    raw.tear_pbt_shrink_next.restype = u32

    raw.tear_pbt_shrink_report.argtypes = [u32, u32, u32]
    raw.tear_pbt_shrink_report.restype = u32

    raw.tear_pbt_shrink_free.argtypes = [u32]
    raw.tear_pbt_shrink_free.restype = None

    raw.tear_pbt_archive_new.argtypes = []
    raw.tear_pbt_archive_new.restype = u32

    raw.tear_pbt_archive_free.argtypes = [u32]
    raw.tear_pbt_archive_free.restype = None

    raw.tear_pbt_archive_merge.argtypes = [u32, u32, u32]
    raw.tear_pbt_archive_merge.restype = u32

    raw.tear_pbt_archive_propose.argtypes = [u32, u64, u32]
    raw.tear_pbt_archive_propose.restype = u32

    raw.tear_pbt_archive_best.argtypes = [u32]
    raw.tear_pbt_archive_best.restype = u32


def _pack_words(words: Sequence[int]) -> tuple[int, bytes | array]:
    n = len(words)
    if n == 0:
        return 0, b""
    if isinstance(words, array) and words.typecode == "Q" and words.itemsize == 8:
        return n, words
    try:
        packed = struct.pack(f"<{n}Q", *words)
    except (struct.error, OverflowError, TypeError) as exc:
        raise CoreError(f"invalid u64 word in sequence: {exc}") from exc
    return n, packed


class CoreLib:
    __slots__ = ("path", "raw")

    def __init__(self, raw: ctypes.CDLL, path: Path | None = None, *, expected_abi: int = ABI_VERSION) -> None:
        self.path = path
        self.raw = raw
        _bind_signatures(raw)
        have = int(raw.tear_pbt_abi_version())
        if have != expected_abi:
            raise CoreError(
                f"tear_pbt: native library speaks ABI {have}, this wrapper speaks {expected_abi}: "
                "rebuild it with `python3 pbt/python/scripts/build_core.py`"
            )

    def send(self, msg: bytes | bytearray | memoryview = b"", words: Sequence[int] = ()) -> int:
        n_words, word_buf = _pack_words(words)
        msg_len = len(msg)
        word_bytes = n_words * 8
        total = word_bytes + msg_len
        assert_u32(total, "scratch bytes")

        ptr = self.raw.tear_pbt_scratch(total)
        if not ptr:
            raise CoreError(self.last_message() or f"input of {total} bytes is too large for tear-pbt-core")

        if word_bytes > 0:
            if isinstance(word_buf, array):
                src_addr, _ = word_buf.buffer_info()
                ctypes.memmove(ptr, src_addr, word_bytes)
            else:
                ctypes.memmove(ptr, word_buf, word_bytes)

        if msg_len > 0:
            if isinstance(msg, bytes):
                ctypes.memmove(ptr + word_bytes, msg, msg_len)
            elif isinstance(msg, bytearray):
                c_buf = (ctypes.c_char * msg_len).from_buffer(msg)
                ctypes.memmove(ptr + word_bytes, c_buf, msg_len)
            else:
                ctypes.memmove(ptr + word_bytes, bytes(msg), msg_len)

        return n_words

    def receive(self) -> tuple[tuple[int, ...], Reader]:
        ptr = self.raw.tear_pbt_out_ptr()
        if not ptr:
            return _EMPTY_WORDS, _EMPTY_READER
        count, msg_len = _HEADER.unpack(ctypes.string_at(ptr, 8))
        if count == 0:
            words = _EMPTY_WORDS
        else:
            words = struct.unpack(f"<{count}Q", ctypes.string_at(ptr + 8, count * 8))
        if msg_len == 0:
            return words, _EMPTY_READER
        msg = ctypes.string_at(ptr + 8 + count * 8, msg_len)
        return words, Reader(msg)

    def receive_words(self) -> tuple[int, ...]:
        ptr = self.raw.tear_pbt_out_ptr()
        if not ptr:
            return _EMPTY_WORDS
        count, _ = _HEADER.unpack(ctypes.string_at(ptr, 8))
        if count == 0:
            return _EMPTY_WORDS
        return struct.unpack(f"<{count}Q", ctypes.string_at(ptr + 8, count * 8))

    def last_message(self) -> str:
        ptr = self.raw.tear_pbt_out_ptr()
        if not ptr:
            return ""
        count, msg_len = _HEADER.unpack(ctypes.string_at(ptr, 8))
        if count == 0 and msg_len == 0:
            return ""
        msg = ctypes.string_at(ptr + 8 + count * 8, msg_len)
        return Reader(msg).str()

    def check(self, status: int) -> int:
        if status == ERROR_STATUS:
            raise CoreError(self.last_message())
        return status

    def check_handle(self, handle: int) -> int:
        if handle == 0:
            raise CoreError(self.last_message())
        return handle


_CORE_LOCK = threading.Lock()
_CORE: CoreLib | None = None


def load_core(path: str | os.PathLike[str] | None = None, *, expected_abi: int = ABI_VERSION) -> CoreLib:
    if path is not None:
        try:
            lib_path = Path(path).resolve(strict=True)
        except OSError as exc:
            raise CoreError(f"failed to load tear-pbt-core library at {path}: {exc}") from exc
    else:
        lib_path = _find_library()
    try:
        cdll = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        raise CoreError(f"failed to load tear-pbt-core library at {lib_path}: {exc}") from exc
    return CoreLib(cdll, lib_path, expected_abi=expected_abi)


def get_core() -> CoreLib:
    global _CORE
    if _CORE is not None:
        return _CORE
    with _CORE_LOCK:
        if _CORE is None:
            _CORE = load_core()
        return _CORE
