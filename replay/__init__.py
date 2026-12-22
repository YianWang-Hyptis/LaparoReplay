__all__ = ["Replay"]


def __getattr__(name):
    # Building the CUDA extensions must not require importing them.
    if name == "Replay":
        from .api import Replay

        return Replay
    raise AttributeError(name)
