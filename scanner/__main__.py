"""Enables ``python -m scanner ...`` (TDD §6.1)."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
