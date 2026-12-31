import json
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import Mock

import pytest

from gpu_queue import admission, performance_admission, performance_window
from gpu_queue.job_controls import eligible_retry
from gpu_queue.models import JobRequest
from gpu_queue.operator_attention import snapshot, start
from gpu_queue.operator_server import make_handler, queue_snapshot
from gpu_queue.queue import GPUQueue, worker_identity
from tests.test_job_controls import act
from tests.test_external_admission import call as external_claim
from tests.test_smoke_admission import command


POLICY = {'schema': 'gpu-greenroom.dispatch-policy.v6', 'mode': 'fifo'}


def enabled(tmp_path, mode='fifo'):
    queue = GPUQueue(tmp_path / 'queue')
    queue.configure_dispatch({**POLICY, 'mode': mode}, owner='test-operator')
    return queue


def submit(queue, marker, *, performance=False, route=None):
    request = JobRequest(
        job_type='command', input_path='', command_cwd=str(marker.parent),
        command_argv=[sys.executable, '-c', f'from pathlib import Path; Path({str(marker)!r}).touch()'],
        route_identity=route or ('test/measurement' if performance else 'test/ordinary'),
        performance_window='Measure frame timing' if performance else None,
    )
    return request, queue.submit(request)


def test_unanswered_performance_job_does_not_hold_execution(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    performance_marker = tmp_path / 'performance-ran'
    ordinary_marker = tmp_path / 'ordinary-ran'

    performance, _ = submit(queue, performance_marker, performance=True)
    submit(queue, ordinary_marker)

    blocking_runner_entries = []
    original_runner = performance_window.runner_command

    def watch_runner(job_dir, request, argv, timeout):
        blocking_runner_entries.append(request.job_id)
        launch = original_runner(job_dir, request, argv, timeout)
        return [sys.executable, '-c',
                'import json,sys;from pathlib import Path;from gpu_queue.performance_window import run;'
                'sys.exit(run(json.loads(Path(sys.argv[1]).read_text()),prompt=lambda _:False))',
                launch[-1]]

    monkeypatch.setattr(performance_window, 'runner_command', watch_runner)
    assert queue.run_one({})
    assert ordinary_marker.is_file(), 'an unanswered prompt must not take the next execution slot'
    assert blocking_runner_entries == []
    assert (queue.queue_dir / 'pending' / performance.job_id / 'status.json').is_file()
    assert not (queue.queue_dir / 'running' / performance.job_id).exists()
    assert not performance_marker.exists()
    lock = queue._try_execution_lock()
    assert lock is not None, 'an unanswered offer must not retain flock'
    lock.close()


def answer_args(offer, action='start'):
    return {'job_id': offer['job_id'], 'attempt_id': offer['attempt_id'],
            'request_digest': offer['request_digest'], 'request_id': 'test-'+action,
            'action': action}


def visible_prompts(queue):
    state = queue_snapshot(queue, 'active')
    attention = snapshot(queue.queue_dir, state, 'http://127.0.0.1:8765/')
    assert not attention['errors']
    return [item['job_id'] for item in attention['items'] if item['kind'] == 'performance-confirmation']


def test_no_offer_behind_earlier_work_and_only_one_measurement_at_a_time(tmp_path):
    queue = enabled(tmp_path, 'two-class')
    submit(queue, tmp_path/'first')
    submit(queue, tmp_path/'second')
    a, first = submit(queue, tmp_path/'measure-a', performance=True)
    b, second = submit(queue, tmp_path/'measure-b', performance=True)
    submit(queue, tmp_path/'later')
    assert queue.run_one({}) and (tmp_path/'first').exists()
    assert visible_prompts(queue) == [], 'the second ordinary job is still ahead'
    assert queue.run_one({}) and (tmp_path/'second').exists()
    assert queue.run_one({}) and (tmp_path/'later').exists()
    assert visible_prompts(queue) == [a.job_id]
    assert not (second/'performance-offer.json').exists()
    offer = performance_admission.read_offer(first)
    performance_admission.answer(queue, **answer_args(offer), source='native')
    assert queue.run_one({}) and (tmp_path/'measure-a').exists()
    assert not queue.run_one({})
    assert visible_prompts(queue) == [b.job_id]


def test_reminder_keeps_place_without_another_measurement_prompt(tmp_path, monkeypatch):
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode':'two-class', 'quick_routes':{'test/fast':'test'}}, owner='test')
    a, first = submit(queue, tmp_path/'measure-a', performance=True)
    assert not queue.run_one({})
    deferred = performance_admission.answer(queue, **answer_args(performance_admission.read_offer(first), 'defer'),
                                             source='operator-console')
    _, second = submit(queue, tmp_path/'measure-b', performance=True, route='test/fast')
    submit(queue, tmp_path/'ordinary')
    assert queue.run_one({}) and (tmp_path/'ordinary').exists()
    assert visible_prompts(queue) == []
    assert not (second/'performance-offer.json').exists()
    monkeypatch.setattr(performance_admission.time, 'time', lambda: deferred['deferred_until']+1)
    assert not queue.run_one({})
    assert visible_prompts(queue) == [a.job_id]


def test_preexisting_duplicate_offers_do_not_authorize_a_second_prompt(tmp_path):
    queue = enabled(tmp_path)
    job, first = submit(queue, tmp_path/'measure-a', performance=True)
    assert not queue.run_one({})
    _, second = submit(queue, tmp_path/'measure-b', performance=True)
    # The previous v6 worker persisted an offer for every pending measurement.
    legacy = performance_admission._offer(second, performance_admission.dispatch.read_request(second/'request.json')[1], None)
    assert visible_prompts(queue) == [job.job_id]
    with pytest.raises(ValueError, match='not next'):
        performance_admission.answer(queue, **answer_args(legacy), source='native')
    for action in ('defer', 'cancel'):
        with pytest.raises(ValueError, match='not next'):
            performance_admission.answer(queue, **answer_args(legacy, action), source='operator-console')
    assert 'decision' not in performance_admission.read_offer(second)
    assert 'decision' not in performance_admission.read_offer(first)


def test_busy_worker_retracts_quiet_prompt_and_refuses_stale_start(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    opened, running, dismissed = (threading.Event() for _ in range(3))

    def prompt(spec, message, *, check_answer):
        opened.set()
        if running.wait(5) and check_answer():
            assert spec.get('withdrawn') is True
            dismissed.set()
            return False  # CoreFoundation returns False on programmatic withdrawal.
        return None

    monkeypatch.setattr(performance_window, '_native_prompt', prompt)
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert opened.wait(5)
        with socket.socket() as server, ThreadPoolExecutor(max_workers=1) as pool:
            server.bind(('127.0.0.1', 0))
            server.listen()
            server.settimeout(5)
            child = ('import socket; s=socket.create_connection(' + repr(server.getsockname())
                     + ',timeout=5); s.recv(1)')
            queue.submit(JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                                    command_argv=[sys.executable, '-c', child], route_identity='test/ordinary'))
            worker = pool.submit(queue.run_one, {})
            with server.accept()[0]:
                submit(queue, tmp_path/'later', performance=True)
                running.set()
                assert not visible_prompts(queue)
                with pytest.raises(ValueError, match='busy'):
                    performance_admission.answer(queue, **answer_args(offer), source='operator-console')
                assert dismissed.wait(2)
                assert 'decision' not in performance_admission.read_offer(path)
            assert worker.result()
        assert visible_prompts(queue) == [job.job_id]
    finally:
        running.set()
        stop.set()


def test_no_quiet_prompt_while_execution_lock_is_busy(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    with queue._try_execution_lock():
        assert not visible_prompts(queue)
        with pytest.raises(ValueError, match='execution owner'):
            performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)),
                                         source='native')
    assert visible_prompts(queue) == [job.job_id]


def test_idle_worker_poll_does_not_retire_an_open_dialog(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, pending = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    before = performance_admission.read_offer(pending)
    opened, release = threading.Event(), threading.Event()
    checks, calls = [], []

    def prompt(spec, message, *, check_answer):
        calls.append(check_answer)
        opened.set()
        release.wait(10)
        return None

    # Observe the open prompt during the worker's transient inspection flock.
    acquire = queue._try_execution_lock
    def observe():
        lock = acquire()
        assert lock is not None
        checks.append(calls[0]())
        return lock

    monkeypatch.setattr(performance_window, '_native_prompt', prompt)
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert opened.wait(5)
        monkeypatch.setattr(queue, '_try_execution_lock', observe)
        assert not queue.run_one({})
        assert checks == [False]
        assert performance_admission.read_offer(pending) == before
        assert visible_prompts(queue) == [job.job_id]
    finally:
        stop.set()
        release.set()


@pytest.mark.parametrize('placement,index', [('previous',0),('second',1),('end',2)])
def test_operator_restores_measurements_in_requested_order(tmp_path, placement, index):
    queue = enabled(tmp_path)
    old, _ = submit(queue, tmp_path/'old', performance=True)
    queue.cancel(old.job_id)
    a, first = submit(queue, tmp_path/'a', performance=True)
    b, _ = submit(queue, tmp_path/'b', performance=True)
    assert not queue.run_one({})
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(first), 'defer'),
                                 source='operator-console')
    result = act(queue, queue.queue_dir/'cancelled'/old.job_id, 'requeue', placement=placement)
    expected = [a.job_id, b.job_id]
    expected.insert(index, result['new_job_id'])
    assert [p.name for p in performance_admission.dispatch.pending_order(queue.queue_dir)] == expected
    assert not queue.run_one({})
    assert visible_prompts(queue) == ([] if index else expected[:1])
    if index:
        queue.cancel(a.job_id)
        expected.remove(a.job_id)
        assert not queue.run_one({})
    assert visible_prompts(queue) == expected[:1]
    record = performance_admission.read_offer(queue.queue_dir/'pending'/expected[0])
    performance_admission.answer(queue, **answer_args(record), source='operator-console')
    assert queue.run_one({})
    assert (queue.queue_dir/'done'/expected[0]).exists()


def test_incompatible_worker_leaves_measurement_passive_and_ordinary_work_flows(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    worker = worker_identity()
    worker['capabilities'].remove(performance_window.CAPABILITY)
    assert not queue.run_one({}, claimant=worker)
    assert not visible_prompts(queue)
    row = queue_snapshot(queue, 'active')['jobs'][0]
    assert performance_window.CAPABILITY in row['performance_offer']['reason']
    submit(queue, tmp_path/'ordinary')
    assert queue.run_one({}, claimant=worker) and (tmp_path/'ordinary').exists()
    assert not queue.run_one({})
    assert visible_prompts(queue) == [job.job_id]
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='native')
    submit(queue, tmp_path/'ordinary2')
    # Withdrawing an accepted Start is itself a poll; other work follows.
    assert queue.run_one({}, claimant=worker) and not (tmp_path/'ordinary2').exists()
    assert queue.run_one({}, claimant=worker) and (tmp_path/'ordinary2').exists()
    assert not (tmp_path/'measure').exists()


def test_worker_headroom_guard_precedes_prompt(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    submit(queue, tmp_path/'measure', performance=True)
    monkeypatch.setenv('GPU_GREENROOM_MIN_FREE_BYTES', str(2**60))
    assert not queue.run_one({})
    assert not visible_prompts(queue)
    assert queue.is_paused()


def test_departed_worker_is_not_an_actionable_offer(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    _, path = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    monkeypatch.setattr(GPUQueue, '_process_start_identity', staticmethod(lambda pid: 'other-process'))
    assert not visible_prompts(queue)
    with pytest.raises(ValueError, match='worker'):
        performance_admission.answer(queue, **answer_args(offer), source='operator-console')


def test_lost_slot_records_actual_native_failure_without_reprompting(tmp_path, monkeypatch):
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode':'two-class', 'quick_routes':{'test/fast':'test'}}, owner='test')
    job, first = submit(queue, tmp_path/'measure-a', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(first)
    seen, returned = [], threading.Event()

    def prompt(spec, message=None, *, check_answer):
        seen.append((spec, message))
        if len(seen)==1:
            submit(queue, tmp_path/'urgent', route='test/fast')
            return True
        returned.set()
        return None

    monkeypatch.setattr(performance_window, '_native_prompt', prompt)
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert returned.wait(5)
        assert len(seen)==2 and seen[1][0].get('admission_error') is True
        assert 'earlier work' in seen[1][1]
        notice = queue.queue_dir/'operator-attention'/('performance-offer-'+offer['attempt_id']+'.notice.json')
        refusal = json.loads(notice.read_text())['rejected_answer']
        assert refusal['action']=='start' and refusal['reason']==seen[1][1]
        assert 'decision' not in performance_admission.read_offer(first)
        assert not visible_prompts(queue)
        assert queue.run_one({}) and (tmp_path/'urgent').exists()
        assert visible_prompts(queue) == [job.job_id]
    finally:
        stop.set()


def test_cancelled_native_question_cannot_speak_for_next_window(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    first, _ = submit(queue, tmp_path/'first', performance=True)
    second, path = submit(queue, tmp_path/'second', performance=True)
    assert not queue.run_one({})
    seen = []
    rejected, release = threading.Event(), threading.Event()

    def intercept(spec, message=None, *, check_answer):
        assert spec['job_id'] == first.job_id
        if not spec.get('admission_error'):
            assert queue.cancel(first.job_id)
            return True  # The original click arrives after cancellation.
        seen.append((message, check_answer))
        rejected.set()
        release.wait()

    monkeypatch.setattr(performance_window, '_native_prompt', intercept)
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert rejected.wait(5)
        assert not queue.run_one({})
        message, should_close = seen[0]
        offer = performance_admission.read_offer(path)
        assert offer['job_id'] == second.job_id
        performance_admission.answer(queue, **answer_args(offer), source='operator-console')
        assert should_close(), 'the first dialog survived a different accepted Start'
        assert 'not accepted' in message and 'Chrome' not in message
    finally:
        stop.set()
        release.set()


def test_rejection_already_superseded_does_not_open_a_popup(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    first, path = submit(queue, tmp_path/'first', performance=True)
    second, successor = submit(queue, tmp_path/'second', performance=True)
    assert not queue.run_one({})
    attempt = performance_admission.read_offer(path)['attempt_id']
    seen, threads = [], []
    clicked = threading.Event()

    def intercept(spec, message=None, *, check_answer):
        seen.append(spec)
        if len(seen) == 1:
            threads.append(threading.current_thread())
            assert queue.cancel(first.job_id)
            assert not queue.run_one({})
            assert performance_admission.read_offer(successor)['job_id'] == second.job_id
            clicked.set()
            return True

    monkeypatch.setattr(performance_window, '_native_prompt', intercept)
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert clicked.wait(5)
        threads[0].join(5)
        assert not threads[0].is_alive()
        marker = queue.queue_dir/'operator-attention'/('performance-offer-'+attempt+'.notice.json')
        assert json.loads(marker.read_text())['rejected_answer']['action'] == 'start'
        assert not any(spec.get('admission_error') for spec in seen)
    finally:
        stop.set()


def test_slot_error_dialog_is_not_another_chrome_or_cancel_request(monkeypatch):
    cf = Mock()
    cf.CFStringCreateWithCString.return_value = 10
    cf.CFUserNotificationReceiveResponse.return_value = 0
    monkeypatch.setattr(performance_window.sys, 'platform', 'darwin')
    monkeypatch.setattr(performance_window, '_notification_library', lambda: cf)
    monkeypatch.setattr(performance_window.ctypes.c_void_p, 'in_dll', lambda *_: Mock(value=100))
    spec = {'job_id':'fixture', 'reason':'test', 'route':'test', 'parked':True, 'admission_error':True}
    assert performance_window._native_prompt(spec, 'Earlier work has priority') is None
    strings = [args.args[1].decode() for args in cf.CFStringCreateWithCString.call_args_list]
    assert any('Earlier work has priority' in s for s in strings)
    assert 'Dismiss' in strings and 'Cancel run' not in strings
    assert not any('Chrome' in s for s in strings)


def test_exact_answer_executes_once_without_a_second_prompt(tmp_path):
    queue = enabled(tmp_path)
    marker = tmp_path / 'measurement'
    job, pending = submit(queue, marker, performance=True)
    assert queue.run_one({}) is False
    offer = performance_admission.read_offer(pending)
    args = {**answer_args(offer), 'source': 'operator-console'}
    with pytest.raises(ValueError, match='changed'):
        performance_admission.answer(queue, **{**args, 'request_digest': '0' * 64})
    answer = performance_admission.answer(queue, **args)
    assert not marker.exists()
    assert performance_admission.answer(queue, **args) == answer
    assert queue.run_one({})
    terminal = queue.queue_dir / 'done' / job.job_id
    perf = json.loads((terminal / 'receipt.json').read_text())['performance_window']
    assert marker.is_file()
    assert perf['attempt_id'] == offer['attempt_id']
    assert perf['status'] == 'complete' and perf['quietness_proved'] is False
    assert not list(terminal.glob('performance-native-*.json'))
    assert queue.run_one({}) is False


def test_unsupported_worker_cannot_dispatch_through_parked_policy(tmp_path):
    from gpu_queue.queue import worker_identity

    queue = enabled(tmp_path)
    job, pending = submit(queue, tmp_path / 'measurement', performance=True)
    submit(queue, tmp_path / 'ordinary')
    identity = worker_identity()
    identity['capabilities'] = [c for c in identity['capabilities']
                                if c != 'performance-admission.v1']
    assert queue.run_one({}, claimant=identity) is False
    assert not (pending / 'performance-offer.json').exists()
    assert not list((queue.queue_dir / 'running').iterdir())


def test_quick_order_is_computed_after_removing_unanswered_offers(tmp_path):
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode': 'two-class', 'quick_routes': {
        'test/measurement': 'fixture', 'test/quick': 'fixture'}}, owner='test-operator')
    parked, _ = submit(queue, tmp_path/'parked', performance=True)
    submit(queue, tmp_path/'normal')
    submit(queue, tmp_path/'quick', route='test/quick')
    assert queue.run_one({})
    assert (tmp_path/'quick').exists() and not (tmp_path/'normal').exists()
    assert queue.get_job(parked.job_id).status.value == 'pending'
    assert queue.run_one({}) and (tmp_path/'normal').exists()


def test_accepted_start_precedes_later_quick_submission(tmp_path):
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode': 'two-class', 'quick_routes': {
        'test/quick': 'fixture'}}, owner='test-operator')
    job, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    old = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(old), source='native')
    submit(queue, tmp_path/'quick', route='test/quick')
    assert queue.run_one({}) and (tmp_path/'parked').exists()
    assert not (tmp_path/'quick').exists()
    assert not visible_prompts(queue)
    receipt = json.loads((queue.queue_dir/'done'/job.job_id/'receipt.json').read_text())
    assert receipt['performance_window']['attempt_id'] == old['attempt_id']
    assert queue.run_one({}) and (tmp_path/'quick').exists()
    assert not queue.run_one({})


def test_accepted_start_precedes_later_quick_external_claim(tmp_path):
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode': 'two-class', 'quick_routes': {
        'fixture/browser': 'fixture'}}, owner='test-operator')
    job, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    ticket = external_claim(queue.queue_dir)
    assert ticket['status'] == 'waiting' and ticket['ahead'] == [job.job_id]
    assert queue.run_one({}) and (tmp_path/'parked').exists()
    held = external_claim(queue.queue_dir)
    assert held['status'] == 'held'
    queue.release_lease(held['leaseId'], released_by='fixture', reason='fixture complete')


def test_earlier_construction_cannot_displace_accepted_measurement(tmp_path):
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode':'two-class', 'quick_routes':{'test/fast':'test'}}, owner='test')
    delayed = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                         command_argv=[sys.executable, '-c', 'pass'],
                         route_identity='test/fast', performance_window='Later publication')
    first, path = submit(queue, tmp_path/'first', performance=True)
    assert delayed.submitted_at < first.submitted_at
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    queued = queue.submit(delayed)
    assert queue.run_one({}) and (tmp_path/'first').exists()
    assert not performance_admission.read_offer(queued)
    receipt = json.loads((queue.queue_dir/'done'/first.job_id/'receipt.json').read_text())
    assert receipt['performance_window']['attempt_id'] == offer['attempt_id']
    assert not queue.run_one({})
    assert visible_prompts(queue) == [delayed.job_id]


def test_pause_releases_an_unclaimed_start_once_and_requires_new_answer(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='native')
    notice = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notice)
    pause = queue.pause(owner='test')
    assert queue.pause(owner='test')['idempotent']
    assert not visible_prompts(queue)
    notice.assert_called_once()
    assert job.job_id in notice.call_args.args[1] and 'did not start' in notice.call_args.args[1]
    assert 'keep the machine quiet' not in notice.call_args.args[1]
    queue.resume(owner='test', epoch=pause['epoch'])
    assert not queue.run_one({}) and not (tmp_path/'measure').exists()
    assert visible_prompts(queue) == [job.job_id]
    assert performance_admission.read_offer(path)['attempt_id'] != offer['attempt_id']
    with pytest.raises(ValueError, match='changed'):
        performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    notice.assert_called_once()


def test_two_workers_keep_unanswered_and_accepted_attempt(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    offered = performance_admission.read_offer(path)
    def second_worker():
        subprocess.run([sys.executable, '-c',
            'import sys; from pathlib import Path; from gpu_queue.queue import GPUQueue; '
            'GPUQueue(Path(sys.argv[1])).run_one({})', str(queue.queue_dir)], check=True)
    second_worker()
    assert performance_admission.read_offer(path)['attempt_id'] == offered['attempt_id']
    assert not queue.run_one({})
    assert visible_prompts(queue) == [job.job_id]
    performance_admission.answer(queue, **answer_args(offered), source='native')
    second_worker()
    assert (tmp_path/'measure').exists()
    receipt = json.loads((queue.queue_dir/'done'/job.job_id/'receipt.json').read_text())
    assert receipt['performance_window']['attempt_id'] == offered['attempt_id']
    assert not queue.run_one({}) and not visible_prompts(queue)


@pytest.mark.parametrize('loss', ['input', 'cwd', 'permission'])
@pytest.mark.parametrize('stage', ['before_offer', 'before_start', 'after_start'])
def test_prepared_measurement_loses_input(tmp_path, stage, loss, monkeypatch):
    notice = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notice)
    queue = enabled(tmp_path)
    script = tmp_path/'measure.py'
    script.write_text("raise AssertionError('must not execute')")
    cwd = tmp_path/'work'
    cwd.mkdir()
    executable = tmp_path/'executable'
    executable.write_text('#!/bin/sh\nexit 13\n')
    executable.chmod(0o700)
    argv = [str(executable)] if loss == 'permission' else [sys.executable, str(script)]
    manifest = dict(command(tmp_path), cwd=str(cwd), argv=argv, performance_window='test')
    plan = admission.prepare(queue, manifest)
    pending = admission.submit_prepared(queue, plan)
    if stage != 'before_offer':
        assert not queue.run_one({})
        assert visible_prompts(queue) == [pending.name]
        args = answer_args(performance_admission.read_offer(pending))
        if stage == 'after_start':
            performance_admission.answer(queue, **args, source='native')
    if loss == 'permission':
        executable.chmod(0o600)
    elif loss == 'cwd':
        cwd.rename(tmp_path/'moved')
    else:
        script.rename(tmp_path/'moved.py')
    if stage == 'before_start':
        with pytest.raises(ValueError, match='validated input'):
            performance_admission.answer(queue, **args, source='native')
    if pending.exists():
        queue.run_one({})
    assert not visible_prompts(queue)
    failed = queue.queue_dir/'failed'/pending.name
    receipt = json.loads((failed/'receipt.json').read_text())
    assert receipt['failure_phase'] == 'validation-invalidated'
    assert receipt['execution_started'] is False
    if stage == 'before_offer':
        assert not (failed/'performance-offer.json').exists()
    if stage == 'after_start':
        notice.assert_called_once()
        assert 'did not start' in notice.call_args.args[1]
    else:
        notice.assert_not_called()
    submit(queue, tmp_path/'ordinary')
    assert queue.run_one({}) and (tmp_path/'ordinary').exists()


@pytest.mark.parametrize('before_start', [True,False])
def test_accepted_start_keeps_exact_input_despite_metadata_change(tmp_path, monkeypatch, before_start):
    queue = enabled(tmp_path)
    script = tmp_path/'measure.py'
    script.write_text("print('measurement')")
    manifest = dict(command(tmp_path), argv=[sys.executable, str(script)], performance_window='test')
    pending = admission.submit_prepared(queue, admission.prepare(queue, manifest))
    assert not queue.run_one({})
    offer = performance_admission.read_offer(pending)
    with monkeypatch.context() as context:
        context.setattr(admission, 'file_binding', Mock(side_effect=AssertionError('rehashing during poll')))
        assert not queue.run_one({})
        assert visible_prompts(queue) == [pending.name]
    if not before_start:
        performance_admission.answer(queue, **answer_args(offer), source='native')
    identical = tmp_path/'identical.py'
    identical.write_bytes(script.read_bytes())
    identical.replace(script)
    if before_start:
        performance_admission.answer(queue, **answer_args(offer), source='native')
    assert queue.run_one({})
    receipt = json.loads((queue.queue_dir/'done'/pending.name/'receipt.json').read_text())
    assert receipt['performance_window']['attempt_id'] == offer['attempt_id']


def test_edit_between_validation_and_offer_cannot_become_current_stamp(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    script = tmp_path/'measure.py'
    script.write_text('pass')
    pending = admission.submit_prepared(queue, admission.prepare(queue, dict(
        command(tmp_path), argv=[sys.executable, str(script)], performance_window='test')))
    original = admission.assert_current
    def edit_after_check(*args):
        original(*args)
        script.write_text("raise AssertionError('changed')")
    monkeypatch.setattr(admission, 'assert_current', edit_after_check)
    queue.run_one({})
    assert not visible_prompts(queue)
    if pending.exists():
        queue.run_one({})
    assert queue.get_job(pending.name).failure_phase == 'validation-invalidated'


@pytest.mark.parametrize('change', ['policy','issuer'])
def test_invalidated_accepted_attempt_still_releases_operator(tmp_path, monkeypatch, change):
    import fcntl
    queue = enabled(tmp_path)
    script = tmp_path/'measure.py'
    script.write_text('pass')
    pending = admission.submit_prepared(queue, admission.prepare(queue, dict(
        command(tmp_path), argv=[sys.executable, str(script)], performance_window='test')))
    assert not queue.run_one({})
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(pending)), source='native')
    notices = []
    def notice(title, text, level):
        with queue._try_execution_lock(), queue.coordination_lock_path.open('a') as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            notices.append(text)
    monkeypatch.setattr(performance_window, 'native_notice', notice)
    if change == 'policy':
        queue.configure_dispatch({**POLICY, 'mode':'two-class'}, owner='test')
    else:
        monkeypatch.setattr(GPUQueue, '_process_start_identity', staticmethod(lambda pid:'replacement'))
    script.rename(tmp_path/'moved')
    assert queue.run_one({}) and not queue.run_one({})
    assert len(notices) == 1 and pending.name in notices[0] and 'did not start' in notices[0]
    receipt = json.loads((queue.queue_dir/'failed'/pending.name/'receipt.json').read_text())
    assert receipt['execution_started'] is False


def test_external_lease_can_pass_an_unanswered_offer(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    held = external_claim(queue.queue_dir)
    assert held['status'] == 'held'
    with pytest.raises(ValueError, match='external holder'):
        performance_admission.answer(queue, **answer_args(offer), source='native')
    queue.release_lease(held['leaseId'], released_by='fixture', reason='fixture complete')
    assert queue.get_job(job.job_id).status.value == 'pending'
    assert not (tmp_path/'parked').exists()


def test_defer_reoffers_without_running_and_fences_late_answer(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    _, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    old = performance_admission.read_offer(path)
    answer = performance_admission.answer(queue, **answer_args(old, 'defer'),
                                          source='native', defer_minutes=5)
    submit(queue, tmp_path/'other')
    assert queue.run_one({}) and (tmp_path/'other').exists()
    assert performance_admission.read_offer(path)['attempt_id'] == old['attempt_id']
    monkeypatch.setattr(performance_admission.time, 'time', lambda: answer['deferred_until'] + 1)
    assert not queue.run_one({})
    fresh = performance_admission.read_offer(path)
    assert fresh['attempt_id'] != old['attempt_id'] and 'decision' not in fresh
    with pytest.raises(ValueError, match='changed'):
        performance_admission.answer(queue, **answer_args(old), source='operator-console')
    assert not (tmp_path/'parked').exists()


def test_cancel_receipt_recovers_interrupted_containment_move(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    move = queue._move_job
    def fail(source, dest):
        raise OSError('simulated crash before rename')
    monkeypatch.setattr(queue, '_move_job', fail)
    with pytest.raises(OSError, match='simulated crash'):
        performance_admission.answer(queue, **answer_args(offer, 'cancel'), source='native')
    monkeypatch.setattr(queue, '_move_job', move)
    assert not queue.run_one({})
    terminal = queue.queue_dir/'cancelled'/job.job_id
    receipt = json.loads((terminal/'receipt.json').read_text())
    state = queue.get_job(job.job_id)
    assert receipt['execution_started'] is False and state.started_at is None
    assert eligible_retry(terminal, job, state)
    assert not (tmp_path/'parked').exists()


def test_real_monitor_action_uses_the_pending_offer(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    server = ThreadingHTTPServer(('127.0.0.1', 0),
        make_handler(queue, 'test-token', local_operator=True, job_control=True))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'

    def post(body, token='test-token'):
        request = Request(base+'/api/performance-offer', data=json.dumps(body).encode(),
                          headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    args = {**answer_args(offer), 'defer_minutes': 5}
    try:
        data = snapshot(queue.queue_dir, queue_snapshot(queue, 'active'), base+'/')
        item, = data['items']
        assert item['job_id'] == job.job_id and item['decision_protocol'] == 'parked.v1'
        assert item['attempt_id'] == offer['attempt_id'] and item['web_action']
        assert data['queue']['running'] == 0
        for body, token, status in [(args, 'wrong', 401), ({**args, 'attempt_id': 'b'*32}, 'test-token', 409)]:
            with pytest.raises(HTTPError) as error:
                post(body, token)
            assert error.value.code == status
        accepted = post(args)
        assert accepted['source'] == 'operator-console' and post(args) == accepted
        assert not snapshot(queue.queue_dir, queue_snapshot(queue, 'active'), base+'/')['items']
        assert queue.run_one({}) and (tmp_path/'parked').exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_monitor_native_prompt_observes_the_exact_shared_answer(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'parked', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    opened, answered, dismissed = (threading.Event() for _ in range(3))
    checks = []

    def prompt(spec, message, *, check_answer):
        checks.append((spec['job_id'], spec['parked'], check_answer()))
        opened.set()
        if answered.wait(5) and check_answer():
            dismissed.set()
        return None

    monkeypatch.setattr(performance_window, '_native_prompt', prompt)
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert opened.wait(5) and checks == [(job.job_id, True, False)]
        submit(queue, tmp_path/'other')
        assert queue.run_one({}) and (tmp_path/'other').exists()
        performance_admission.answer(queue, **answer_args(offer, 'defer'), source='operator-console')
        answered.set()
        assert dismissed.wait(5)
        assert queue.get_job(job.job_id).status.value == 'pending'
    finally:
        answered.set()
        stop.set()


@pytest.mark.parametrize('flags, reply', [(0, None), (1, True), (3, None), (9, None)])
def test_parked_native_dismiss_is_not_a_job_decision(monkeypatch, flags, reply):
    cf = Mock()
    cf.CFStringCreateWithCString.return_value = 10
    def response(*args):
        args[-1]._obj.value = flags
        return 0
    cf.CFUserNotificationReceiveResponse.side_effect = response
    monkeypatch.setattr(performance_window.sys, 'platform', 'darwin')
    monkeypatch.setattr(performance_window, '_notification_library', lambda: cf)
    monkeypatch.setattr(performance_window.ctypes.c_void_p, 'in_dll', lambda *_: Mock(value=100))
    spec = {'job_id': 'test', 'reason': 'measure', 'route': 'fixture', 'parked': True}
    assert performance_window._native_prompt(spec) is reply
    labels = [call.args[1] for call in cf.CFStringCreateWithCString.call_args_list]
    assert b'Dismiss' in labels and b'Cancel run' not in labels


@pytest.mark.parametrize('deferred', [False, True])
def test_published_offer_owns_the_question_even_if_an_older_request_arrives(tmp_path, deferred):
    queue = enabled(tmp_path)
    late = JobRequest(job_type='command', input_path='', command_argv=[sys.executable, '-V'],
                      performance_window='Delayed publication')
    first, path = submit(queue, tmp_path/'first', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    if deferred:
        performance_admission.answer(queue, **answer_args(offer, 'defer'), source='native')
    second = queue.submit(late)
    assert not queue.run_one({})
    assert visible_prompts(queue) == ([] if deferred else [first.job_id])
    assert performance_admission.read_offer(second) is None
    assert performance_admission.read_offer(path)['attempt_id'] == offer['attempt_id']


@pytest.mark.parametrize('control', ['own-hold', 'other-barrier', 'policy', 'cancel', 'console-cancel'])
def test_control_retires_permission_once_before_the_next_poll(tmp_path, monkeypatch, control):
    queue = enabled(tmp_path)
    req = JobRequest(job_type='command', input_path='', command_argv=[sys.executable, '-V'],
                     agent_id='fixture-owner', repo_root=str(tmp_path), command_cwd=str(tmp_path),
                     cooperative_checkpoint=True, performance_window='Adjustment')
    path = queue.submit(req)
    assert not queue.run_one({})
    before = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(before), source='native')
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    if control == 'policy':
        queue.configure_dispatch({**POLICY, 'mode':'two-class'}, owner='test')
    elif control == 'console-cancel':
        from tests.test_cancellation import cancel
        assert cancel(queue, req)['status'] == 'cancelled'
    elif control == 'cancel':
        assert queue.cancel(req.job_id)
    else:
        target = path if control == 'own-hold' else queue.submit(JobRequest(
            job_type='command', input_path='', command_argv=[sys.executable, '-V'],
            agent_id='fixture-owner', repo_root=str(tmp_path), command_cwd=str(tmp_path),
            cooperative_checkpoint=True, performance_window='Other'))
        act(queue, target, 'pause', allow_bypass=control == 'own-hold')
        act(queue, target, 'resume')
    notices.assert_called_once()
    assert req.job_id in notices.call_args.args[1] and 'did not start' in notices.call_args.args[1]
    if not control.endswith('cancel'):
        assert not queue.run_one({})
        assert visible_prompts(queue) == [req.job_id]
        assert performance_admission.read_offer(path)['attempt_id'] != before['attempt_id']
    notices.assert_called_once()


@pytest.mark.parametrize('stage', ['offer', 'answer', 'claim'])
@pytest.mark.parametrize('loss', ['cwd', 'executable', 'definition'])
def test_real_submission_input_change_is_unstarted(tmp_path, monkeypatch, stage, loss):
    from gpu_queue.cli import _load_job_types
    queue = enabled(tmp_path)
    registry = queue.queue_dir / 'job_types.json'
    cwd = tmp_path / 'launch'
    cwd.mkdir()
    exe = tmp_path / 'command'
    exe.write_text('#!/bin/sh\nexit 0\n')
    exe.chmod(0o700)
    if loss == 'definition':
        registry.write_text(json.dumps({'probe': {'cmd': [sys.executable, '-V']}}))
        path = queue.submit(JobRequest(job_type='probe', input_path='', performance_window='probe'))
    else:
        subprocess.run([sys.executable, '-m', 'gpu_queue.cli', '--queue-dir', str(queue.queue_dir),
                        'submit-command', '--repo-root', str(tmp_path), '--cwd', str(cwd),
                        '--route-identity', 'test/measurement', '--performance-window', 'Test',
                        '--', str(exe)], check=True, capture_output=True, text=True)
        path = next((queue.queue_dir/'pending').iterdir())
        assert not (path / 'validation.json').exists()
    def poll():
        return queue.run_one(_load_job_types(queue.queue_dir, strict=True))
    if stage != 'offer':
        assert not poll()
        offer = performance_admission.read_offer(path)
        assert visible_prompts(queue) == [path.name]
        if stage == 'claim':
            performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    if loss == 'cwd':
        cwd.rename(tmp_path / 'moved')
    elif loss == 'executable':
        exe.chmod(0o600)
    else:
        registry.write_text(json.dumps({'probe': {}}))
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    if stage == 'answer':
        with pytest.raises(ValueError):
            performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    assert poll()
    assert not list((queue.queue_dir / 'running').iterdir())
    receipt = json.loads((queue.queue_dir/'failed'/path.name/'receipt.json').read_text())
    assert receipt['execution_started'] is False and receipt['failure_phase'] == 'validation-invalidated'
    assert notices.call_count == int(stage == 'claim')
    assert not poll() and not visible_prompts(queue)


@pytest.mark.parametrize('rich', [False, True])
def test_registered_measurement_runs_the_offered_definition_only(tmp_path, rich):
    from gpu_queue.cli import _load_job_types
    queue = enabled(tmp_path)
    registry = queue.queue_dir / 'job_types.json'
    argv = [sys.executable, '-c', 'import time;time.sleep(.1);print("{value}")']
    definition = {'cmd':argv, 'defaults':{'value':'fallback'}, 'env':{'LOCAL_SECRET':'never-record-me'}} if rich else argv
    registry.write_text(json.dumps({'probe':definition}))
    path = queue.submit(JobRequest(job_type='probe', input_path='', params={'value':'offered'},
                                   performance_window='probe'))
    assert not queue.run_one(_load_job_types(queue.queue_dir))
    assert 'never-record-me' not in (path/'performance-offer.json').read_text()
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    if rich:
        registry.write_text(json.dumps({'probe':[sys.executable, '-c', 'raise AssertionError()']}))
    assert queue.run_one(_load_job_types(queue.queue_dir))
    if rich:
        receipt = json.loads((queue.queue_dir/'failed'/path.name/'receipt.json').read_text())
        assert receipt['execution_started'] is False
    else:
        assert (queue.queue_dir/'done'/path.name/'stdout.log').read_text().strip() == 'offered'


def test_direct_lease_cannot_steal_accepted_start(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measurement', performance=True)
    assert not queue.run_one({})
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    import os
    assert queue.claim_lease(owner='other', pid=os.getpid(), agent_id='fixture', repo_root=str(tmp_path),
                             effective_route='test/other', backend='test', device='cpu',
                             profile='fixture', supports_checkpoints=False, interruptible=True,
                             raise_on_blocked=False) is None
    assert queue.run_one({}) and (tmp_path/'measurement').exists()


@pytest.mark.parametrize('accepted', [False, True])
def test_worker_shutdown_retires_its_own_offers_before_exit(tmp_path, monkeypatch, accepted):
    from types import SimpleNamespace
    from gpu_queue import cli
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'command', performance=True)
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    monkeypatch.setattr(cli, 'get_queue', lambda args: queue)
    offered = []
    poll = queue.run_one

    def last_poll(*args, **kw):
        assert not poll(*args, **kw)
        item = performance_admission.read_offer(path)
        offered.append(item)
        if accepted:
            performance_admission.answer(queue, **answer_args(item), source='operator-console')
        queue.request_worker_shutdown()
        return False

    monkeypatch.setattr(queue, 'run_one', last_poll)
    cli.cmd_worker(SimpleNamespace(queue_dir=queue.queue_dir, poll=0))
    assert not (tmp_path/'command').exists()
    assert notices.call_count == int(accepted)
    inactive = performance_admission.read_offer(path)
    assert not visible_prompts(queue)
    if accepted:
        assert inactive is None
    else:
        assert 'worker' not in inactive and inactive['place_at'] == offered[0]['place_at']
    with pytest.raises(ValueError, match='changed'):
        performance_admission.answer(queue, **answer_args(offered[0]), source='native')
    assert not GPUQueue(queue.queue_dir).run_one({})
    assert visible_prompts(queue) == [job.job_id]
    assert notices.call_count == int(accepted)


def test_other_worker_shutdown_leaves_the_issuer_in_charge(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'command', performance=True)
    assert not queue.run_one({})
    item = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(item), source='native')
    before = performance_admission.read_offer(path)
    probe = """
from gpu_queue import cli
from types import SimpleNamespace
from gpu_queue.queue import GPUQueue
import sys
queue = GPUQueue(sys.argv[1])
queue.request_worker_shutdown()
cli.get_queue = lambda args: queue
cli.cmd_worker(SimpleNamespace(queue_dir=sys.argv[1], poll=0))
"""
    subprocess.run([sys.executable, '-c', probe, str(queue.queue_dir)], check=True)
    assert performance_admission.read_offer(path) == before
    assert queue.run_one({}) and (tmp_path/'command').exists()


def test_console_pause_resume_retires_accepted_attempt(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'marker', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(
        queue, 'test-token', local_operator=True, job_control=True, admission_control=True))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def post(route, **body):
        url = f'http://127.0.0.1:{server.server_port}/api/{route}'
        with urlopen(Request(url, data=json.dumps(body).encode(), headers={
                'Authorization':'Bearer test-token', 'Content-Type':'application/json'})) as response:
            return json.load(response)
    try:
        assert post('performance-offer', **answer_args(offer), defer_minutes=5)['action'] == 'start'
        paused = post('pause', request_id='pause', requested_by='operator')
        assert paused['effective_paused'] and not queue.run_one({})
        assert post('pause', request_id='pause', requested_by='operator') == paused
        post('resume', request_id='resume', requested_by='operator', epoch=paused['epoch'])
        assert not queue.run_one({}) and not (tmp_path/'marker').exists()
        assert performance_admission.read_offer(path)['attempt_id'] != offer['attempt_id']
        notices.assert_called_once()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize('deferred', [True, False])
def test_legacy_offer_keeps_its_place(tmp_path, deferred):
    import time
    queue = enabled(tmp_path)
    delayed = JobRequest(job_type='command', input_path='', command_argv=[sys.executable, '-V'],
                         performance_window='delayed')
    job, path = submit(queue, tmp_path/'first', performance=True)
    # Original v6 records had no worker, launch or place fields.
    record = {'schema': performance_admission.SCHEMA, 'job_id': job.job_id,
              'request_digest': performance_admission.dispatch.read_request(path/'request.json')[1],
              'offered_at': time.time(), 'attempt_id': 'a'*32}
    if deferred:
        now = time.time()
        record['decision'] = dict(action='defer', request_id='legacy', source='native',
                                  decided_at=now, defer_seconds=300, deferred_until=now+300)
    performance_admission.dispatch.atomic_write(path/'performance-offer.json', record)
    late = queue.submit(delayed)
    assert not queue.run_one({})
    assert not performance_admission.read_offer(late)
    assert visible_prompts(queue) == ([] if deferred else [job.job_id])


def test_manual_quick_before_first_question_selects_measurement(tmp_path):
    queue = enabled(tmp_path, 'two-class')
    submit(queue, tmp_path/'slow', performance=True)
    fast, path = submit(queue, tmp_path/'fast', performance=True)
    digest = performance_admission.dispatch.read_request(path/'request.json')[1]
    queue.override_dispatch(job_id=fast.job_id, service_class='quick', request_digest=digest,
                            request_id='2a337359-2cad-4d75-a484-42f9b95635d4', requested_by='operator')
    assert performance_admission.dispatch.pending_order(queue.queue_dir)[0] == path
    assert not queue.run_one({})
    assert visible_prompts(queue) == [fast.job_id]


@pytest.mark.parametrize('malformed', [True, False])
def test_registered_probe_cannot_break_or_retarget_the_launch(tmp_path, malformed):
    from gpu_queue.cli import _load_job_types
    queue = enabled(tmp_path)
    probe = [1] if malformed else [sys.executable, '-c',
        'import os; os.symlink("/usr/bin/false", "true"); print("ok")']
    config = {'cmd':['true'], 'cwd':str(tmp_path), 'env':{'PATH':str(tmp_path)+':/usr/bin:/bin'},
              'runtime_identity_cmd':probe}
    (queue.queue_dir/'job_types.json').write_text(json.dumps({'probe':config}))
    path = queue.submit(JobRequest(job_type='probe', input_path='', performance_window='probe'))
    registry = _load_job_types(queue.queue_dir, strict=True)
    if malformed:
        assert queue.run_one(registry)
        receipt = json.loads((queue.queue_dir/'failed'/path.name/'receipt.json').read_text())
        assert receipt['execution_started'] is False
    else:
        assert not queue.run_one(registry)
        offer = performance_admission.read_offer(path)
        performance_admission.answer(queue, **answer_args(offer), source='native')
        assert queue.run_one(registry)
        assert (tmp_path/'true').is_symlink()
        receipt = json.loads((queue.queue_dir/'done'/path.name/'receipt.json').read_text())
        assert receipt['workload_argv'][0] == offer['launch']['executable']
    assert not list((queue.queue_dir / 'running').iterdir())
    submit(queue, tmp_path/'following')
    assert queue.run_one(registry) and (tmp_path/'following').exists()


def test_running_cancel_ignores_malformed_unrelated_offer(tmp_path):
    from tests.test_cancellation import cancel, wait_until
    queue = enabled(tmp_path)
    _, pending = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    req = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
        command_argv=[sys.executable, '-c', 'from pathlib import Path; import time; Path("started").touch()\n'
                      'while not Path("stop").exists(): time.sleep(.02)'])
    queue.submit(req)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(queue.run_one, {})
        try:
            wait_until(lambda: (tmp_path/'started').exists())
            (pending/'performance-offer.json').write_text('{}')
            state = queue.get_job(req.job_id)
            assert cancel(queue, req, status='running', started=state.started_at)['status'] == 'cancelling'
            wait_until(worker.done)
        finally:
            (tmp_path/'stop').touch()
        assert worker.result()
    assert queue.get_job(req.job_id).status.value == 'cancelled'


@pytest.mark.parametrize('external', [False, True])
def test_dead_worker_withdrawal_precedes_new_claim(tmp_path, external):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    # No CLI exit callback: the replacement must detect a departed issuer.
    script = """
import sys
from pathlib import Path
from gpu_queue import performance_admission as p
from gpu_queue.queue import GPUQueue
q = GPUQueue(Path(sys.argv[1]))
assert not q.run_one({})
item = p.read_offer(next((q.queue_dir/'pending').iterdir()))
p.answer(q, job_id=item['job_id'], attempt_id=item['attempt_id'], request_id='ok',
         request_digest=item['request_digest'], action='start', source='native')
"""
    subprocess.run([sys.executable, '-c', script, str(queue.queue_dir)], check=True)
    if external:
        first = external_claim(queue.queue_dir)
        assert first['status'] == 'waiting'
        assert not (queue.queue_dir/'leases/current.json').exists()
    else:
        submit(queue, tmp_path/'ordinary')
        queue.run_one({})
        assert not (tmp_path/'ordinary').exists()
    assert not (tmp_path/'measure').exists()
    releases = list(queue.control_receipts_dir.glob('*withdrawal.json'))
    assert len(releases) == 1
    assert json.loads(releases[0].read_text())['attempts'][0]['job_id'] == job.job_id
    if external:
        held = external_claim(queue.queue_dir)
        assert held['status'] == 'held'
        queue.release_lease(held['leaseId'], released_by='fixture', reason='finished')
    else:
        assert queue.run_one({}) and (tmp_path/'ordinary').exists()



def test_withdrawal_fences_claims_without_holding_queue_locks(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    submit(queue, tmp_path/'ordinary')
    observed = []

    def releasing(*args):
        # The native notifier can take time. No other worker can race ahead.
        with queue._try_execution_lock(), queue._coordination_lock():
            observed.append('unlocked')
        observed.append(GPUQueue(queue.queue_dir).run_one({}))
        observed.append(external_claim(queue.queue_dir)['status'])

    monkeypatch.setattr(performance_window, 'native_notice', releasing)
    queue.configure_dispatch({**POLICY, 'mode':'two-class'}, owner='test')
    assert observed == ['unlocked', False, 'waiting']
    assert not (tmp_path/'ordinary').exists()
    assert queue.run_one({}) and (tmp_path/'ordinary').exists()


@pytest.mark.parametrize('competitor', ['worker', 'lease', 'ticket'])
@pytest.mark.parametrize('fault', [False, True])
def test_input_failure_release_before_claim(tmp_path, monkeypatch, competitor, fault):
    import os
    queue = enabled(tmp_path)
    program = tmp_path / 'measurement'
    program.symlink_to(sys.executable)
    path = queue.submit(JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                                  command_argv=[str(program), '-V'], performance_window='test'))
    assert not queue.run_one({})
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    if competitor == 'worker':
        submit(queue, tmp_path/'ordinary')
    program.unlink()
    seen = []

    def compete():
        if competitor == 'worker':
            return GPUQueue(queue.queue_dir).run_one({})
        if competitor == 'ticket':
            return external_claim(queue.queue_dir)['status'] == 'held'
        return queue.claim_lease(owner='other', pid=os.getpid(), agent_id='fixture', repo_root=str(tmp_path),
                                 effective_route='test/other', backend='test', device='cpu',
                                 profile='fixture', supports_checkpoints=False, interruptible=True,
                                 raise_on_blocked=False) is not None

    def notice(*args):
        with queue._try_execution_lock(), queue._coordination_lock():
            seen.append('unlocked')
        seen.append(compete())
        if fault:
            raise OSError('notification unavailable')

    monkeypatch.setattr(performance_window, 'native_notice', notice)
    assert queue.run_one({})
    receipt = json.loads((queue.queue_dir/'failed'/path.name/'receipt.json').read_text())
    assert receipt['execution_started'] is False
    assert seen == ['unlocked', False]
    assert compete()
    if competitor != 'worker':
        queue.release_lease(queue.lease_status().lease_id, released_by='fixture', reason='finished')


@pytest.mark.parametrize('quick', [True, False])
def test_unanswered_place_survives_clean_replacement(tmp_path, quick):
    from types import SimpleNamespace
    from unittest.mock import patch
    from gpu_queue import cli
    queue = enabled(tmp_path, 'two-class')
    queue.configure_dispatch({**POLICY, 'mode': 'two-class', 'quick_routes': {
        'test/quick': 'fixture'}}, owner='test-operator')
    delayed = JobRequest(job_type='command', input_path='', command_argv=[sys.executable, '-V'],
                         performance_window='delayed')
    first, path = submit(queue, tmp_path/'first', performance=True)
    assert not queue.run_one({})
    original = performance_admission.read_offer(path)
    if quick:
        submit(queue, tmp_path/'late', performance=True, route='test/quick')
    else:
        queue.submit(delayed)
    assert visible_prompts(queue) == [first.job_id]
    queue.request_worker_shutdown()
    with patch.object(cli, 'get_queue', return_value=queue):
        cli.cmd_worker(SimpleNamespace(queue_dir=queue.queue_dir, poll=0))
    replacement = GPUQueue(queue.queue_dir)
    assert not visible_prompts(replacement)
    with pytest.raises(ValueError, match='changed'):
        performance_admission.answer(replacement, **answer_args(original), source='native')
    assert not replacement.run_one({})
    assert visible_prompts(replacement) == [first.job_id]
    assert performance_admission.read_offer(path)['attempt_id'] != original['attempt_id']


def test_probe_replacing_bound_target_cannot_launch(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    alias = tmp_path/'bound'
    alias.symlink_to('/usr/bin/true')
    program = tmp_path/'replacement'
    program.write_text('#!/bin/sh\ntouch ran\n')
    program.chmod(0o700)
    probe = [sys.executable, '-c', 'import os; os.symlink("replacement","new"); os.replace("new","bound")']
    registry = {'probe': {'cmd':[str(alias)], 'cwd':str(tmp_path), 'runtime_identity_cmd':probe}}
    path = queue.submit(JobRequest(job_type='probe', input_path='', performance_window='probe'))
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    assert not queue.run_one(registry)
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='native')
    assert queue.run_one(registry)
    assert alias.samefile(program) and not (tmp_path/'ran').exists()
    receipt = json.loads((queue.queue_dir/'failed'/path.name/'receipt.json').read_text())
    assert receipt['workload_argv'][0] == str(alias)
    assert receipt['performance_window']['workload_started'] is False
    assert receipt['performance_window']['phase'] == 'validation-invalidated'
    assert notices.call_count == 1


@pytest.mark.parametrize('withdrawn', [True, False])
def test_only_prestart_withdrawal_updates_existing_dialog(monkeypatch, withdrawn):
    cf = Mock()
    cf.CFStringCreateWithCString.return_value = 10
    cf.CFUserNotificationCreate.return_value = 20
    cf.CFUserNotificationUpdate.return_value = 0
    cf.CFUserNotificationCancel.return_value = 0
    cf.CFUserNotificationReceiveResponse.return_value = 0
    monkeypatch.setattr(performance_window.ctypes.c_void_p, 'in_dll', lambda *_: Mock(value=100))
    monkeypatch.setattr(performance_window.sys, 'platform', 'darwin')
    monkeypatch.setattr(performance_window, '_notification_library', lambda: cf)
    spec = {'job_id':'first', 'route':'test', 'reason':'timing', 'parked':True}

    def settled():
        spec['withdrawn'] = withdrawn
        return True

    assert not performance_window._native_prompt(spec, check_answer=settled)
    assert cf.CFUserNotificationCreate.call_count == 1
    assert cf.CFUserNotificationUpdate.call_count == int(withdrawn)
    assert not cf.CFUserNotificationDisplayNotice.called
    if withdrawn:
        assert cf.CFUserNotificationUpdate.call_args.args[0] == 20
        labels = [call.args[1].decode() for call in cf.CFStringCreateWithCString.call_args_list]
        assert all('keep using Chrome' not in label and 'keep working' not in label for label in labels)
        assert any('first' in label and 'withdrawn' in label for label in labels)
        assert 'Start measurement' not in labels[labels.index('Greenroom: offer withdrawn'):]
    else:
        cf.CFUserNotificationCancel.assert_called_once_with(20)


@pytest.mark.parametrize('when', ['answer', 'probe'])
def test_confirmation_binds_working_directory(tmp_path, monkeypatch, when):
    queue = enabled(tmp_path)
    for folder in ('a', 'b'):
        (tmp_path/folder).mkdir()
        (tmp_path/folder/'measure.py').write_text('from pathlib import Path; Path("ran").touch()')
    active = tmp_path/'active'
    active.symlink_to('a')
    replacement = tmp_path/'replacement'
    replacement.symlink_to('b')
    config = {'cmd':[sys.executable, 'measure.py'], 'cwd':str(active)}
    if when == 'probe':
        config['runtime_identity_cmd'] = [
            sys.executable, '-c', f'import os; os.replace({str(replacement)!r}, {str(active)!r})']
    path = queue.submit(JobRequest(job_type='registered', input_path='', performance_window='timing'))
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    assert not queue.run_one({'registered':config})
    offer = performance_admission.read_offer(path)
    if when == 'answer':
        replacement.replace(active)
        with pytest.raises(ValueError, match='directory'):
            performance_admission.answer(queue, **answer_args(offer), source='native')
        assert not visible_prompts(queue)
        return
    performance_admission.answer(queue, **answer_args(offer), source='native')
    assert queue.run_one({'registered':config})
    assert active.samefile(tmp_path/'b') and not (active/'ran').exists()
    failed = queue.queue_dir/'failed'/path.name
    receipt = json.loads((failed/'receipt.json').read_text())
    assert receipt['performance_window']['workload_started'] is False
    assert receipt['performance_window']['attempt_id'] == offer['attempt_id']
    assert notices.call_count == 1


@pytest.mark.parametrize('transition', ['retire', 'cancel', 'web', 'web-finished'])
@pytest.mark.parametrize('while_open', [True, False])
def test_native_result_crosses_offer_loss(tmp_path, monkeypatch, transition, while_open):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'ran', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    specs, threads = [], []
    entered = threading.Event()

    def prompt(spec, message=None, *, check_answer):
        specs.append(spec)
        if spec.get('admission_error'):
            assert not check_answer()
            return None
        threads.append(threading.current_thread())
        entered.set()
        assert not check_answer()
        if transition == 'retire':
            performance_admission.withdraw_worker(queue)
        elif transition == 'cancel':
            assert queue.cancel(job.job_id)
        else:
            performance_admission.answer(queue, **answer_args(offer), source='operator-console')
            if transition == 'web-finished':
                assert queue.run_one({})
        if while_open:
            assert check_answer()
            return False  # Programmatic dismissal, never an explicit Cancel.
        return True

    monkeypatch.setattr(performance_window, '_native_prompt', prompt)
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert entered.wait(5)
        threads[0].join(5)
        assert not threads[0].is_alive()
        marker = queue.queue_dir/'operator-attention'/('performance-offer-'+offer['attempt_id']+'.notice.json')
        result = json.loads(marker.read_text())
        assert 'error' not in result
        if transition.startswith('web'):
            assert len(specs) == 1 and not specs[0].get('withdrawn')
            assert 'rejected_answer' not in result
            actual = path if transition == 'web' else queue.queue_dir/'done'/path.name
            assert performance_admission.read_offer(actual)['decision']['action'] == 'start'
        elif while_open:
            assert len(specs) == 1 and specs[0].get('withdrawn')
            assert 'withdrawn_at' in result
        else:
            assert len(specs) == 2 and specs[1]['admission_error']
            assert result['rejected_answer']['action'] == 'start'
        if transition == 'retire':
            assert 'decision' not in performance_admission.read_offer(path)
        if transition == 'cancel':
            assert (queue.queue_dir/'cancelled'/job.job_id).exists()
    finally:
        stop.set()


@pytest.mark.parametrize('structured', [True, False])
def test_external_ticket_cannot_request_measurement(tmp_path, structured):
    queue = enabled(tmp_path)
    request = JobRequest(job_type='external-lease-admission', input_path='', performance_window='timer')
    if structured:
        request.command_argv = [sys.executable, '-V']
    with pytest.raises(ValueError, match='external-lease-admission'):
        queue.submit(request)
    assert external_claim(queue.queue_dir)['status'] == 'held'


def test_persisted_external_measurement_fails_before_offer(tmp_path):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'never', performance=True)
    job.job_type = 'external-lease-admission'
    (path/'request.json').write_text(job.to_json())
    assert queue.run_one({})
    assert not visible_prompts(queue)
    receipt = json.loads((queue.queue_dir/'failed'/job.job_id/'receipt.json').read_text())
    assert receipt['execution_started'] is False and 'external-lease-admission' in receipt['error_message']
    assert external_claim(queue.queue_dir)['status'] == 'held'


def test_maintenance_admission_survives_execution_lock_release(tmp_path):
    import os
    queue = enabled(tmp_path)
    def claim():
        return queue.claim_lease(owner='test', pid=os.getpid(), agent_id='test', repo_root=str(tmp_path),
            effective_route='test', backend='test', device='cpu', profile='test', supports_checkpoints=False,
            interruptible=False, raise_on_blocked=False)

    with queue._try_execution_lock():
        pause = queue.pause(owner='test', contention_class='dispatch-maintenance')
        assert claim() is None
    assert queue.is_paused() and claim() is None
    queue.panic(owner='operator')
    assert claim() is None
    with performance_admission.release_fence(queue.queue_dir):
        from gpu_queue.queue import PauseStateError
        with pytest.raises(PauseStateError):
            queue.resume(owner='test', expected_pause=pause['pause_state'])
        assert claim() is None
    assert claim() is None
    queue.panic(owner='second')
    assert claim() is None
    queue.resume(epoch=pause['epoch'], owner='second', expected_pause=queue.pause_state())
    ordinary = queue.pause(owner='test')
    lease = claim()
    assert lease is not None
    queue.release_lease(lease.lease_id, released_by='test', reason='finished')
    queue.resume(epoch=ordinary['epoch'], owner='test')


@pytest.mark.parametrize('result', ['ok', 'failed', 'deadline', 'cancel', 'cancel-release'])
def test_runtime_probe_belongs_to_controlled_job(tmp_path, monkeypatch, result):
    from tests.test_cancellation import cancel, wait_until
    queue = enabled(tmp_path)
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    if result == 'cancel-release':
        # Force the real interval before the parent next polls cancellation.
        from gpu_queue import cancellation
        monkeypatch.setattr(cancellation, 'wait', lambda q, path, state, proc, timeout: proc.wait())
    probe = [sys.executable, '-c',
             'from pathlib import Path; import time; print("identity"); Path("checking").touch()\n'
             'while not Path("release").exists(): time.sleep(.02)\n'
             f'raise SystemExit({7 if result == "failed" else 0})']
    registry = {'probe': {'cmd':[sys.executable, '-c', 'from pathlib import Path; Path("ran").touch()'],
                          'cwd':str(tmp_path), 'runtime_identity_cmd':probe,
                          'timeout':1 if result == 'deadline' else None}}
    job = JobRequest(job_type='probe', input_path='', performance_window='probe')
    path = queue.submit(job)
    assert not queue.run_one(registry)
    assert not (tmp_path/'checking').exists()
    prompt, = snapshot(queue.queue_dir, queue_snapshot(queue), 'http://127.0.0.1:8765/')['items']
    assert 'runtime check before measurement' in prompt['summary']
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='native')
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(queue.run_one, registry)
        try:
            wait_until(lambda: (tmp_path/'checking').exists())
            state = queue.get_job(job.job_id)
            assert state.child_process_group and state.child_start_identity
            current = queue.queue_dir/'running'/job.job_id
            proof = performance_window.read_receipt(current/'performance-window.json', job)
            assert proof['phase'] == 'runtime_identity' and not proof['workload_started']
            if result == 'ok':
                from gpu_queue.operator_attention import OWNER_GRACE_SECONDS
                def attention_after(seconds):
                    return snapshot(queue.queue_dir, queue_snapshot(queue), 'http://127.0.0.1:8765/',
                                    now=proof['probe_started_at'] + seconds)['items']
                assert not attention_after(1)
                assert not attention_after(121)
                event, = (queue.queue_dir/'job-feedback').glob('*.json')
                assert 'startup' in json.loads(event.read_text())['text']
                item, = attention_after(122 + OWNER_GRACE_SECONDS)
                assert item['kind'] == 'runtime-overrun' and 'startup' in item['summary']
                assert 'measurement has not started' in item['summary']
            assert not (tmp_path/'ran').exists()
            assert not notices.called
            if result in ('cancel', 'cancel-release'):
                assert cancel(queue, job, status='running', started=state.started_at)['status'] == 'cancelling'
            if result in ('deadline', 'cancel'):
                wait_until(worker.done)
        finally:
            (tmp_path/'release').touch()
        assert worker.result()
    assert notices.call_count == 1
    terminal = 'done' if result == 'ok' else 'cancelled' if result.startswith('cancel') else 'failed'
    receipt = json.loads((queue.queue_dir/terminal/job.job_id/'receipt.json').read_text())
    assert (tmp_path/'ran').exists() is (result == 'ok')
    if result == 'cancel-release':
        assert receipt['performance_window']['status'] == 'cancelled'
        assert receipt['performance_window']['workload_started'] is False
        assert receipt['failure_phase'] == 'operator_cancelled'
        lock = queue._try_execution_lock()
        assert lock is not None
        lock.close()
    if result in ('ok', 'failed'):
        assert receipt['runtime_identity']['stdout'] == 'identity\n'
        assert receipt['runtime_identity']['exit_code'] == (0 if result == 'ok' else 7)
        assert receipt['runtime_identity']['executable']['sha256']
    if result in ('failed', 'deadline'):
        assert receipt['failure_phase'] == 'runtime_identity'
        assert receipt['performance_window']['workload_started'] is False


@pytest.mark.parametrize('changed', ['declaration', 'entrypoint'])
@pytest.mark.parametrize('stage', ['before-offer', 'before-start', 'after-start'])
def test_producer_owns_measurement_input_through_dispatch(tmp_path, monkeypatch, stage, changed):
    queue = enabled(tmp_path)
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    script = tmp_path/'run.py'
    script.write_text('from pathlib import Path; Path("ran").touch()\n')
    declaration = tmp_path/'.gpu-greenroom-producer.json'
    declaration.write_text(json.dumps({'schema':'gpu-greenroom.producer-checkpoints.v1',
                                       'entrypoints':['run.py']}))
    req = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                     repo_root=str(tmp_path), command_argv=[sys.executable, 'run.py'],
                     performance_window='Producer change')
    path = queue.submit(req)
    assert '_producer_checkpoint' in json.loads((path/'request.json').read_text())['params']
    if stage != 'before-offer':
        assert not queue.run_one({})
        assert visible_prompts(queue) == [req.job_id]
        offer = performance_admission.read_offer(path)
        if stage == 'after-start':
            performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    source = declaration if changed == 'declaration' else script
    source.write_text(source.read_text() + '\n')
    if stage == 'before-start':
        with pytest.raises(ValueError, match='producer checkpoint'):
            performance_admission.answer(queue, **answer_args(offer), source='operator-console')
        assert visible_prompts(queue) == []
    assert queue.run_one({})
    failed = queue.queue_dir/'failed'/req.job_id
    receipt = json.loads((failed/'receipt.json').read_text())
    assert receipt['failure_phase'] == 'validation-invalidated'
    assert receipt['execution_started'] is False and 'producer checkpoint' in receipt['error_message']
    assert not (tmp_path/'ran').exists()
    assert notices.call_count == int(stage == 'after-start')
    if stage == 'before-offer':
        assert not (failed/performance_admission.OFFER).exists()


@pytest.mark.parametrize('stage', ['retarget', 'unchanged', 'launch-script', 'launch-declaration'])
def test_declared_path_survives_offer_and_final_lock_wait(tmp_path, monkeypatch, stage):
    queue = enabled(tmp_path)
    notices = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notices)
    script = tmp_path/'initial.py'
    script.write_text('from pathlib import Path; Path("ran").write_text("initial")')
    link = tmp_path/'run.py'
    link.symlink_to(script)
    declaration = tmp_path/'.gpu-greenroom-producer.json'
    declaration.write_text(json.dumps({'schema':'gpu-greenroom.producer-checkpoints.v1',
                                       'entrypoints':['run.py']}))
    req = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                     repo_root=str(tmp_path), command_argv=[sys.executable, 'run.py'],
                     performance_window='Producer binding')
    path = queue.submit(req)
    next_job, _ = submit(queue, tmp_path/'second', performance=True)
    assert not queue.run_one({}) and visible_prompts(queue) == [req.job_id]
    offer = performance_admission.read_offer(path)
    if stage == 'retarget':
        other = tmp_path/'other.py'
        other.write_text(script.read_text())
        (tmp_path/'new').symlink_to(other)
        (tmp_path/'new').replace(link)
        assert visible_prompts(queue) == []
        assert queue.run_one({})
        with pytest.raises((ValueError, FileNotFoundError)):
            performance_admission.answer(queue, **answer_args(offer), source='operator-console')
        receipt = json.loads((queue.queue_dir/'failed'/req.job_id/'receipt.json').read_text())
        assert receipt['failure_phase'] == 'validation-invalidated' and not receipt['execution_started']
        assert not (tmp_path/'ran').exists() and not notices.called
    else:
        performance_admission.answer(queue, **answer_args(offer), source='operator-console')
        if stage.startswith('launch-'):
            # Edit only after the last coordination wait, before returning the
            # real lock to the runner. No effect on earlier dispatch checks.
            runner = performance_window.runner_command
            def inject(*args, **kwargs):
                launch = runner(*args, **kwargs)
                wrapper = """
import json, sys
from contextlib import contextmanager
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from gpu_queue.queue import GPUQueue
from gpu_queue.performance_window import run
spec = json.loads(Path(sys.argv[1]).read_text())
lock = GPUQueue._coordination_lock
@contextmanager
def edit(queue):
    with lock(queue):
        if json.loads(Path(spec['receipt_path']).read_text())['phase'] == 'launch':
            src = Path(sys.argv[3])
            src.write_text(src.read_text() + '\\n# changed')
            Path('edited').touch()
        yield
GPUQueue._coordination_lock = edit
sys.exit(run(spec))
"""
                from pathlib import Path
                return [launch[0], '-c', wrapper, launch[-1], str(Path(launch[1]).parent.parent),
                        str(script if stage == 'launch-script' else declaration)]
            monkeypatch.setattr(performance_window, 'runner_command', inject)
        assert queue.run_one({})
        if stage == 'unchanged':
            assert (tmp_path/'ran').read_text() == 'initial'
        else:
            assert (tmp_path/'edited').exists()
            assert not (tmp_path/'ran').exists()
            report = json.loads((queue.queue_dir/'failed'/req.job_id/'performance-window.json').read_text())
            assert report['phase'] == 'validation-invalidated' and not report['workload_started']
        assert notices.call_count == 1
    assert not queue.run_one({}) and visible_prompts(queue) == [next_job.job_id]


def test_accepted_start_tracks_preparation_before_runner_receipt(tmp_path, monkeypatch):
    from gpu_queue import runtime_history
    from gpu_queue.operator_attention import OWNER_GRACE_SECONDS
    from tests.test_cancellation import wait_until

    queue = enabled(tmp_path)
    marker = tmp_path/'ran'
    request, path = submit(queue, marker, performance=True)
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    accepted = performance_admission.answer(queue, **answer_args(offer), source='native')
    preparing, release = threading.Event(), threading.Event()
    generation = runtime_history.generation

    def hold(root):
        preparing.set()
        release.wait()
        return generation(root)

    monkeypatch.setattr(runtime_history, 'generation', hold)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(queue.run_one, {})
        try:
            wait_until(preparing.is_set)
            current = queue.queue_dir/'running'/request.job_id
            assert not (current/'performance-window.json').exists()
            def attention(elapsed):
                state = queue_snapshot(queue, 'active')
                return snapshot(queue.queue_dir, state, 'http://127.0.0.1:8765/',
                                now=accepted['decided_at'] + elapsed)

            initial = attention(1)
            assert not initial['errors'] and not initial['items']
            assert not attention(121)['items']
            event, = (queue.queue_dir/'job-feedback').glob('*.json')
            assert 'startup' in json.loads(event.read_text())['text']
            warning, = attention(122 + OWNER_GRACE_SECONDS)['items']
            assert warning['title'] == 'Check measurement startup'
            assert not marker.exists()
            assert not (current/'cancel-request.json').exists()
        finally:
            release.set()
        assert worker.result()
    assert marker.exists()
    assert not attention(123 + OWNER_GRACE_SECONDS)['items']


@pytest.mark.parametrize('stage', ['submit', 'pending', 'offered', 'fresh'])
def test_prepared_entry_must_still_cover_actual_program(tmp_path, monkeypatch, stage):
    import shutil
    queue = enabled(tmp_path)
    (tmp_path/'actual'/'sub').mkdir(parents=True)
    (tmp_path/'alias').symlink_to('actual/sub')
    original = "require('fs').writeFileSync('ran','selected')"
    (tmp_path/'actual'/'run.js').write_text(original)
    (tmp_path/'run.js').write_text(original)
    argv = [shutil.which('node'), 'alias/../run.js']
    manifest = dict(command(tmp_path), cwd=str(tmp_path), argv=argv, performance_window='test')
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    with monkeypatch.context() as legacy:
        if stage != 'fresh':
            # b00aa0f recorded the unnormalized path. Use the normal validator
            # and plan digests, including for an already submitted plan.
            legacy.setattr(admission, 'entry_script', lambda args, cwd: [str(tmp_path/args[1])])
        plan = admission.prepare(queue, manifest)
        if stage in {'pending', 'offered'}:
            path = admission.submit_prepared(queue, plan)
        if stage == 'offered':
            assert not queue.run_one({}) and visible_prompts(queue) == [path.name]
    if stage == 'offered':
        assert not visible_prompts(queue)
    if stage == 'submit':
        with pytest.raises(ValueError, match='prepare again'):
            admission.submit_prepared(queue, plan)
        return
    if stage == 'fresh':
        path = admission.submit_prepared(queue, plan)
        assert not queue.run_one({})
        performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    (tmp_path/'run.js').write_text(original.replace('selected', 'other'))
    assert queue.run_one({})
    assert not (tmp_path/'ran').exists()
    receipt = json.loads((queue.queue_dir/'failed'/path.name/'receipt.json').read_text())
    assert receipt['failure_phase'] == 'validation-invalidated' and not receipt['execution_started']
    assert not visible_prompts(queue)


@pytest.mark.parametrize('reaper', ['monitor', 'worker', 'during-check', 'final-check'])
def test_unclaimed_start_releases_quiet_and_keeps_the_job(tmp_path, monkeypatch, reaper):
    queue = enabled(tmp_path)
    first, path = submit(queue, tmp_path/'first', performance=True)
    _, later = submit(queue, tmp_path/'second', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    decision = performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    active = performance_admission.read_offer(path)
    clock = Mock(wraps=performance_admission.time)
    monkeypatch.setattr(performance_admission, 'time', clock)
    clock.time.return_value = decision['decided_at'] + 1
    notifications = Mock()
    monkeypatch.setattr(performance_window, 'native_notice', notifications)
    def advance():
        # Leave the issuer alive and the process identity unchanged.
        clock.time.return_value = decision['decided_at'] + 1675
    if reaper == 'during-check':
        clock.time.return_value = decision['decided_at'] + 14.999
        original = performance_admission._worker_blocker
        def cross_deadline(*args):
            clock.time.return_value = decision['decided_at'] + 15.001
            return original(*args)
        monkeypatch.setattr(performance_admission, '_worker_blocker', cross_deadline)
    elif reaper == 'final-check':
        real = admission.assert_pending
        def validate(*args):
            result = real(*args)
            advance()
            return result
        monkeypatch.setattr(admission, 'assert_pending', validate)
    else:
        advance()
    if reaper == 'monitor':
        submitted = threading.Event()
        notifications.side_effect = lambda *_: submitted.set()
        monkeypatch.setattr(performance_window, '_native_prompt', Mock(return_value=None))
        stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
        try:
            assert submitted.wait(3), 'monitor must release a Start even without another worker poll'
        finally:
            stop.set()
    else:
        assert queue.run_one({})
    assert not (tmp_path/'first').exists()
    assert not any((queue.queue_dir/'running').iterdir())
    assert path.exists() and not (tmp_path/'second').exists()
    assert (path/'performance-offers'/(offer['attempt_id']+'.json')).is_file()
    assert notifications.call_count == 1 and 'not started' in notifications.call_args.args[0]
    assert not visible_prompts(queue)
    with pytest.raises(ValueError):
        performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    # A replacement cannot use the old Start. The same job can be approved anew.
    assert not queue.run_one({})
    fresh = performance_admission.read_offer(path)
    assert fresh['attempt_id'] != active['attempt_id'] and 'decision' not in fresh
    assert visible_prompts(queue) == [first.job_id]
    assert fresh['place_at'] == offer['place_at'] and not performance_admission.read_offer(later)
    retry, = snapshot(queue.queue_dir, queue_snapshot(queue), 'http://127.0.0.1:8765/')['items']
    assert retry['missed_pickup'] and retry['web_action']
    assert notifications.call_count == 1
    performance_admission.answer(queue, **answer_args(fresh), source='operator-console')
    assert queue.run_one({}) and (tmp_path/'first').exists()
    assert not (tmp_path/'second').exists()


@pytest.mark.parametrize('interpreter', ['node', 'python'])
@pytest.mark.parametrize('retarget', [False, True])
def test_with_bound_interpreter_use_the_script_actually_run(tmp_path, monkeypatch, interpreter, retarget):
    import shutil
    queue = enabled(tmp_path)
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    monkeypatch.setenv('HOME', str(tmp_path))
    if interpreter == 'node':
        program = shutil.which('node')
        assert program
        (tmp_path/'actual'/'sub').mkdir(parents=True)
        (tmp_path/'alias').symlink_to('actual/sub')
        declared = 'actual/run.js'
        spelling = 'alias/../run.js'
        script = tmp_path/'run.js'
        body = "require('fs').writeFileSync('ran', 'PAYLOAD')"
    else:
        program = sys.executable
        declared = 'run.py'
        spelling = '~/run.py'
        script = tmp_path/spelling
        script.parent.mkdir()
        body = "from pathlib import Path; Path('ran').write_text('PAYLOAD')"

    (tmp_path/declared).write_text(body.replace('PAYLOAD', 'declared'))
    other = tmp_path/('other'+script.suffix)
    other.write_text(body.replace('PAYLOAD', 'substitute'))
    script.symlink_to(tmp_path/declared)
    (tmp_path/'.gpu-greenroom-producer.json').write_text(json.dumps({
        'schema':'gpu-greenroom.producer-checkpoints.v1', 'entrypoints':[declared]}))
    request = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                         repo_root=str(tmp_path), command_argv=[program, spelling],
                         performance_window='Bound interpreter')
    path = queue.submit(request)
    assert '_producer_checkpoint' in json.loads((path/'request.json').read_text())['params']
    other_job, _ = submit(queue, tmp_path/'next', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    if retarget:
        (tmp_path/'new').symlink_to(other)
        (tmp_path/'new').replace(script)
        # Independent check: the unchanged literal argument now names the substitute.
        subprocess.run([program, spelling], cwd=tmp_path, check=True)
        assert (tmp_path/'ran').read_text() == 'substitute'
        (tmp_path/'ran').rename(tmp_path/'interpreter-witness')
    assert queue.run_one({})
    if retarget:
        assert not (tmp_path/'ran').exists()
        receipt = json.loads((queue.queue_dir/'failed'/request.job_id/'receipt.json').read_text())
        assert receipt['failure_phase'] == 'validation-invalidated' and not receipt['execution_started']
    else:
        assert (tmp_path/'ran').read_text() == 'declared'
    assert not queue.run_one({}) and visible_prompts(queue) == [other_job.job_id]


@pytest.mark.parametrize('target', ['second.py', 'missing/../loop'])
def test_cyclic_declared_sibling_cannot_disable_dispatch(tmp_path, target):
    queue = enabled(tmp_path)
    (tmp_path/'run.py').write_text('raise AssertionError')
    sibling = tmp_path/'second.py'
    sibling.symlink_to('run.py')
    (tmp_path/'.gpu-greenroom-producer.json').write_text(json.dumps({
        'schema':'gpu-greenroom.producer-checkpoints.v1', 'entrypoints':['run.py','second.py']}))
    req = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                     repo_root=str(tmp_path), command_argv=[sys.executable, 'run.py'],
                     performance_window='Cyclic alias')
    queue.submit(req)
    later, _ = submit(queue, tmp_path/'later', performance=True)
    assert not queue.run_one({}) and visible_prompts(queue) == [req.job_id]
    (tmp_path/'loop').symlink_to('loop')
    (tmp_path/'new').symlink_to(target)
    (tmp_path/'new').replace(sibling)
    assert visible_prompts(queue) == []
    assert queue.run_one({})
    receipt = json.loads((queue.queue_dir/'failed'/req.job_id/'receipt.json').read_text())
    assert receipt['failure_phase'] == 'validation-invalidated' and not receipt['execution_started']
    assert not queue.run_one({}) and visible_prompts(queue) == [later.job_id]


def test_maintenance_release_loses_authority_on_panic(tmp_path):
    # Escalation keeps this epoch for the running job and watchers.
    from gpu_queue.queue import PauseStateError
    queue = enabled(tmp_path)
    pause = queue.pause(owner='installer', contention_class='dispatch-maintenance')
    assert queue.pause_state() == pause['pause_state']
    with performance_admission.release_fence(queue.queue_dir):
        queue.panic(owner='operator', kill_unmanaged_webgpu=False)
        with pytest.raises(PauseStateError):
            queue.resume(owner='installer', epoch=pause['epoch'], expected_pause=pause['pause_state'])
    panic = queue.pause_state()
    assert panic['contention_class'] == 'panic' and panic['owner'] == 'operator'
    for fields in ({'epoch':pause['epoch']}, {}):
        with pytest.raises(PauseStateError, match='panic'):
            queue.resume(owner='installer', **fields)
    assert not queue.resume(owner='operator', epoch=panic['epoch'], expected_pause=panic)['effective_paused']


@pytest.mark.parametrize('receipted', [False, True])
def test_monitor_resume_applies_only_to_the_displayed_pause(tmp_path, receipted):
    queue = enabled(tmp_path)
    hold = queue.pause(owner='prior', contention_class='manual')
    queue.panic(owner='operator', kill_unmanaged_webgpu=False)
    panic = queue.pause_state()
    handler = make_handler(queue.queue_dir if receipted else queue, 'secret',
                           admission_control=receipted, job_control=True, local_operator=True)
    api = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=api.serve_forever, daemon=True)
    actions = iter(['stale','legacy','current','missing'])
    def release(**fields):
        payload = json.dumps({'requested_by':'operator-console', 'request_id':next(actions),
                              'epoch':panic['epoch'], **fields}).encode()
        with urlopen(Request(f'http://127.0.0.1:{api.server_port}/api/resume', data=payload,
                            headers={'Authorization':'Bearer secret','Content-Type':'application/json'})) as reply:
            return json.load(reply)
    try:
        thread.start()
        for stale in ({'expected_pause':hold['pause_state']}, {}):
            with pytest.raises(HTTPError) as exc:
                release(**stale)
            assert exc.value.code == 409 and queue.pause_state() == panic
        assert release(expected_pause=panic)['previous_pause'] == panic
        with pytest.raises(HTTPError) as exc:
            release(expected_pause=panic)
        assert exc.value.code == 409
    finally:
        if thread.ident is not None:
            api.shutdown()
            thread.join()
        api.server_close()


def test_resolved_command_preserves_hint_and_rejects_substitution(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    req = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
                     command_argv=['touch', 'ran'], runtime_hint={'expected_seconds':1},
                     performance_window='Resolved command')
    path = queue.submit(req)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    performance_admission.answer(queue, **answer_args(offer), source='native')
    assert queue.run_one({}) and (tmp_path/'ran').exists()
    row, = queue_snapshot(queue)['jobs']
    assert not row.get('runtime_hint_error')
    assert row['runtime_hint_comparison']['successful']
    file = queue.queue_dir/'done'/req.job_id/'receipt.json'
    receipt = json.loads(file.read_text())
    assert receipt['workload_argv'] == [offer['launch']['executable'], 'ran']
    for wrong in ([sys.executable, 'ran'], [offer['launch']['executable'], 'different']):
        file.write_text(json.dumps({**receipt, 'workload_argv':wrong}))
        row, = queue_snapshot(queue)['jobs']
        assert 'conflicts' in row['runtime_hint_error']


def test_dismiss_is_local_to_this_notice_and_web_can_still_answer(tmp_path, monkeypatch):
    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'measured', performance=True)
    _, later = submit(queue, tmp_path/'second', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    shown = threading.Event()
    threads = []

    def dismiss(*args, **kwargs):
        threads.append(threading.current_thread())
        shown.set()
        return None

    monkeypatch.setattr(performance_window, '_native_prompt', dismiss)
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
    try:
        assert shown.wait(5)
        threads[0].join(5)
        marker = queue.queue_dir/'operator-attention'/('performance-offer-'+offer['attempt_id']+'.notice.json')
        assert json.loads(marker.read_text())['dismissed_at'] >= offer['offered_at']
        # A new monitor must see the dismissal without relying on in-memory state.
        stop.set()
        from gpu_queue import operator_attention
        load_record = operator_attention.load
        inspected = threading.Event()
        def observe_marker(name, *args):
            record = load_record(name, *args)
            if name == marker and record.get('dismissed_at'):
                inspected.set()
            return record
        monkeypatch.setattr(operator_attention, 'load', observe_marker)
        stop = start(queue.queue_dir, 'http://127.0.0.1:8765/')
        assert inspected.wait(5)
        assert performance_admission.read_offer(path) == offer
        assert not queue.run_one({})
        assert visible_prompts(queue) == [job.job_id]
        assert performance_admission.read_offer(later) is None
        performance_admission.answer(queue, **answer_args(offer), source='operator-console')
        assert queue.run_one({}) and (tmp_path/'measured').exists()
        assert len(threads) == 1
    finally:
        stop.set()
