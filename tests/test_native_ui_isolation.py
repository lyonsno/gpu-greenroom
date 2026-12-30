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


def test_preflight_and_command_cannot_override_test_isolation(tmp_path, monkeypatch):
    from gpu_queue import admission
    from gpu_queue.queue import GPUQueue
    from tests.test_smoke_admission import command, preflight

    queue = GPUQueue(tmp_path / 'queue')
    monkeypatch.setenv('GPU_GREENROOM_PRIVATE_FIXTURE', 'not-for-validation')
    flag = 'GPU_GREENROOM_DISABLE_NATIVE_UI'
    check = preflight(tmp_path)
    probe = tmp_path / 'validate.py'
    # Record the child environment without ever calling the platform UI.
    probe.write_text(
        "import os, pathlib\n"
        "assert 'GPU_GREENROOM_PRIVATE_FIXTURE' not in os.environ\n"
        "pathlib.Path('preflight-isolation').write_text(os.getenv('GPU_GREENROOM_DISABLE_NATIVE_UI', 'absent'))\n"
        + probe.read_text()
    )
    manifest = dict(command(tmp_path), preflight=check, env={flag: '0'}, argv=[
        sys.executable, '-c', "import os, pathlib; pathlib.Path('job-isolation').write_text("
        "os.getenv('GPU_GREENROOM_DISABLE_NATIVE_UI', 'absent'))"])
    admission.submit_prepared(queue, admission.prepare(queue, manifest))
    assert queue.run_one({})
    assert [(tmp_path / name).read_text() for name in ('preflight-isolation', 'job-isolation')] == ['1', '1']
