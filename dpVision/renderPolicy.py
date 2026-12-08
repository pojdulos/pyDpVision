"""Viewer-local rendering policy context for scene traversal."""

from contextvars import ContextVar
from contextlib import contextmanager


_CURRENT_VIEWER = ContextVar("dpVision_current_render_viewer", default=None)


@contextmanager
def rendering_in_viewer(viewer):
    """Expose the current viewer only during its synchronous scene traversal."""
    token = _CURRENT_VIEWER.set(viewer)
    try:
        yield
    finally:
        _CURRENT_VIEWER.reset(token)


def current_viewer():
    """Return the viewer rendering the current synchronous scene traversal."""
    return _CURRENT_VIEWER.get()
