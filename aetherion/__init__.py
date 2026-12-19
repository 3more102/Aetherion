"""Aetherion language model package."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Aetherion, ModelConfig

__all__ = ["Aetherion", "ModelConfig"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Offline task scoring uses only the standard library. Load PyTorch only
    # when a caller explicitly requests the public model classes.
    from .model import Aetherion, ModelConfig

    globals().update(Aetherion=Aetherion, ModelConfig=ModelConfig)
    return globals()[name]


def __dir__():
    return sorted(set(globals()) | set(__all__))
