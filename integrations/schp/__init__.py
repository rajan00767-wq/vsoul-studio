"""Local SCHP model package."""

from typing import NoReturn


def raise_checkpoint_unavailable() -> NoReturn:
    raise RuntimeError("LICENSE_UNVERIFIED: SCHP checkpoint loading has been removed")
