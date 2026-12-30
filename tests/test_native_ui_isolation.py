"""Exercise the production notification entry points without ever opening a dialog."""

import subprocess
import sys

import pytest

from gpu_queue import performance_window


def test_default_test_process_cannot_open_native_ui(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("test reached the system notification library")

    monkeypatch.setattr(performance_window.sys, 'platform', 'darwin')
    monkeypatch.setattr(performance_window.ctypes, 'CDLL', forbidden)
    with pytest.raises(RuntimeError, match='native UI disabled'):
        performance_window.native_notice('Fixture', 'Fixture', 1)
    with pytest.raises(RuntimeError, match='native UI disabled'):
        performance_window._native_prompt({})


def test_worker_children_inherit_native_ui_isolation():
    probe = """
from gpu_queue import performance_window as window
def forbidden(*args, **kwargs):
    raise AssertionError('child reached the system notification library')
window.sys.platform = 'darwin'
window.ctypes.CDLL = forbidden
try:
    window.native_notice('Fixture', 'Fixture', 1)
except RuntimeError as error:
    assert 'native UI disabled' in str(error)
else:
    raise AssertionError('child incorrectly reported a successful notice')
"""
    subprocess.run([sys.executable, '-c', probe], check=True)
