"""Isolate the historical in-memory reader interface."""

from contextvars import ContextVar

frames = ContextVar("legacy_frames")


def get_adapter(name):
    if name != "legacy_table":
        raise ValueError("Use the 0.9 training entry point")
    return lambda *a, **kw: frames.get()
