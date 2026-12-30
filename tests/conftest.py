"""A temporary queue is not a temporary macOS login session."""

import pytest


def pytest_configure(config):
    # Set before test collection, including for worker and runner subprocesses.
    isolation = pytest.MonkeyPatch()
    isolation.setenv('GPU_GREENROOM_DISABLE_NATIVE_UI', '1')
    config.add_cleanup(isolation.undo)
