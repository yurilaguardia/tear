"""Entry point for `python -m tear_cli`."""

from __future__ import annotations

from . import main

if __name__ == "__main__":
    raise SystemExit(main(exec_process=True))
