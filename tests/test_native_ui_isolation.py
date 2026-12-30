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
    import json
    receipt = json.loads(next(queue.queue_dir.glob('done/*/receipt.json')).read_text())
    assert receipt['effective_env'][flag] == '1'
    assert receipt['injected_env'][flag] == '1'


def test_manifest_cannot_claim_suppression_for_real_worker(tmp_path, monkeypatch):
    import json
    from gpu_queue.queue import GPUQueue
    from gpu_queue.models import JobRequest

    flag = performance_window.DISABLE_NATIVE_UI
    monkeypatch.delenv(flag, raising=False)
    queue = GPUQueue(tmp_path / 'queue')
    req = JobRequest(job_type='command', input_path='', command_env={flag: '1'},
                     command_argv=[sys.executable, '-c', f"import os; assert '{flag}' not in os.environ"])
    queue.submit(req)
    assert queue.run_one({})
    job = queue.queue_dir / 'done' / req.job_id
    assert json.loads((job / 'request.json').read_text())['command_env'][flag] == '1'
    receipt = json.loads((job / 'receipt.json').read_text())
    assert flag not in receipt['effective_env'] and flag not in receipt['injected_env']


def test_web_witness_completion_stays_off_desktop(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock
    from tests import native_attention_witness as witness
    from tests.test_performance_completion import cpu_prompt

    monkeypatch.delenv(performance_window.DISABLE_NATIVE_UI, raising=False)
    monkeypatch.setattr(sys, 'platform', 'darwin')
    loader = Mock(side_effect=AssertionError('attempt to load the native notification library'))
    monkeypatch.setattr(performance_window, 'ctypes', Mock(CDLL=loader))
    monkeypatch.setattr(sys, 'argv', ['witness', '--output', str(tmp_path), '--port', '0'])
    monkeypatch.setattr(witness, 'signal', Mock())
    monkeypatch.setattr(witness, 'ThreadingHTTPServer', Mock(return_value=Mock(server_port=0)))
    original = performance_window.runner_command
    monkeypatch.setattr(performance_window, "runner_command", original)

    # Supply Start to the real runner and wait for its worker without a server or user.
    def start(*a, **kw):
        performance_window.runner_command = original
        cpu_prompt(monkeypatch)
        return Mock()

    monkeypatch.setattr(witness, 'start', start)
    def sync(*, target, args, daemon):
        return Mock(start=lambda: target(*args), is_alive=lambda: False)
    monkeypatch.setattr(witness, 'threading', Mock(Thread=sync))
    witness.main()
    job = next((tmp_path / 'queue' / 'done').iterdir())
    notice = json.loads((job / 'performance-completion-notice.json').read_text())
    loader.assert_not_called()
    assert 'native UI disabled' in notice['error']


def test_suppressed_interactive_native_witness_refuses_in_primary_report(tmp_path):
    import json
    probe = """
from unittest.mock import Mock
from tests import native_attention_witness as witness
witness.performance_window.ctypes = Mock(CDLL=Mock(side_effect=AssertionError('UI escape')))
witness.ThreadingHTTPServer = Mock(return_value=Mock(server_port=0))
witness.main()
"""
    result = subprocess.run([sys.executable, '-c', probe, '--output', str(tmp_path),
                             '--port', '0', '--native'], text=True, capture_output=True)
    report = json.loads((tmp_path / 'witness.json').read_text())
    assert result.returncode != 0 and report['phase'] == 'failed'
    assert report['native_requested'] is True and report['native'] is False
    assert 'native UI disabled' in report['error'] and not (tmp_path / 'queue').exists()


@pytest.mark.parametrize('isolated', [True, False])
def test_receipt_uses_launch_environment_even_if_worker_flag_changes(tmp_path, monkeypatch, isolated):
    import json
    from gpu_queue.queue import GPUQueue
    from gpu_queue.models import JobRequest

    queue = GPUQueue(tmp_path / 'queue')
    key = performance_window.DISABLE_NATIVE_UI
    monkeypatch.setenv(key, '1' if isolated else '0')
    req = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                     command_env={key: '0' if isolated else '1'},
                     command_argv=[sys.executable, '-c',
                                   f"import os,pathlib; pathlib.Path('seen').write_text(os.getenv('{key}',''))"])
    queue.submit(req)
    settle = queue._quiesce_owned_child
    def change_worker_flag(*args, **kw):
        result = settle(*args, **kw)
        assert (tmp_path/'seen').read_text() == ('1' if isolated else '')
        monkeypatch.setenv(key, '0' if isolated else '1')
        return result
    monkeypatch.setattr(queue, '_quiesce_owned_child', change_worker_flag)
    assert queue.run_one({})
    receipt = json.loads((queue.queue_dir / 'done' / req.job_id / 'receipt.json').read_text())
    expected = '1' if isolated else None
    assert receipt['injected_env'].get(key) == expected
    assert receipt['effective_env'].get(key) == expected
