from __future__ import annotations

import os


def encode(text: str) -> str:
    if not text:
        return ""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        run = 1
        while i + run < n and text[i + run] == ch:
            run += 1
        escaped = ch.replace("\\", "\\\\").replace(":", "\\:")
        out.append(f"{run}:{escaped};")
        i += run
    return "".join(out)


def decode(encoded: str, *, plant_bug: bool | None = None) -> str:
    if plant_bug is None:
        plant_bug = os.environ.get("PLANT_BUG") == "1"
    if not encoded:
        return ""
    out: list[str] = []
    i = 0
    n = len(encoded)
    while i < n:
        sep = encoded.index(":", i)
        count_str = encoded[i:sep]
        if plant_bug:
            count = int(count_str[0])
        else:
            count = int(count_str)
        i = sep + 1
        if i < n and encoded[i] == "\\":
            i += 1
        ch = encoded[i]
        i += 1
        if i >= n or encoded[i] != ";":
            raise ValueError(f"Expected ';' at offset {i}")
        i += 1
        out.append(ch * count)
    return "".join(out)
