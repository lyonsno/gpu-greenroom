"""Exact-job cancellation requests and an optional producer cleanup hook."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import threading
import time

from .admission_control import sync_directory, write_durable
from .models import JobState, JobStatus


CAPABILITY = 'job-cancellation.v1'
SCHEMA = 'gpu-greenroom.job-cancellation.v1'


def read_request(job, state):
    try:
        record = json.loads((job/'cancel-request.json').read_text())
    except FileNotFoundError:
        return None
    if (not isinstance(record, dict) or record.get('schema') != SCHEMA
            or record.get('job_id') != state.job_id
            or record.get('expected_started_at') != state.started_at
            or record.get('request_digest') != hashlib.sha256((job/'request.json').read_bytes()).hexdigest()
            or type(record.get('force')) is not bool):
        raise ValueError('cancellation request identity is unverified')
    return record


def parent_request(queue, job_id):
    if not isinstance(job_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',job_id):
        raise ValueError('invalid continuation parent identity')
    matches = [queue.queue_dir/status.value/job_id for status in JobStatus
               if (queue.queue_dir/status.value/job_id/'cancel-request.json').exists()]
    if len(matches) > 1:
        raise ValueError('continuation parent cancellation is ambiguous')
    if not matches:
        return None
    parent = matches[0]
    return read_request(parent, JobState.from_json((parent/'status.json').read_text()))


def cancel_successor(queue, stage, parent, record):
    """Called under coordination authority for this exact unstarted handoff."""
    state = JobState.from_json((stage/'status.json').read_text())
    raw = (stage/'request.json').read_bytes()
    if (state.job_id != stage.name or json.loads(raw).get('params',{}).get('continuation_of')!=parent
            or state.status not in {JobStatus.PENDING,JobStatus.CANCELLED} or state.started_at is not None):
        raise ValueError('checkpoint successor state identity changed')
    destination = queue.queue_dir/'cancelled'/state.job_id
    if destination.exists() and destination!=stage:
        raise ValueError('cancelled successor identity is already present')
    identity = {'schema':'gpu-greenroom.checkpoint-cancellation.v1','parent_job_id':parent,
        'parent_request_digest':record['request_digest'],'parent_started_at':record['expected_started_at'],
        'job_id':stage.name,'request_sha256':hashlib.sha256(raw).hexdigest()}
    intent_path = stage/'successor-cancel.json'
    if intent_path.exists():
        intent = json.loads(intent_path.read_text())
        if not isinstance(intent,dict) or any(intent.get(key)!=value for key,value in identity.items()):
            raise ValueError('successor cancellation intent identity changed')
    else:
        if state.status != JobStatus.PENDING:
            raise ValueError('cancelled successor has no replayable cancellation intent')
        commit = json.loads((stage/'checkpoint-handoff.json').read_text())
        if (commit.get('next_request_sha256')!=identity['request_sha256']
                or commit.get('next_state_sha256')!=hashlib.sha256((stage/'status.json').read_bytes()).hexdigest()):
            raise ValueError('unstarted successor bytes changed before cancellation')
        intent = {**identity,'parent_cancellation':record}
        write_durable(intent_path,intent)
    if state.status == JobStatus.PENDING:
        state.status, state.finished_at = JobStatus.CANCELLED, time.time()
        state.failure_phase = 'parent_cancelled'
        state.error_message = f'Checkpoint parent {parent} was cancelled'
        write_durable(stage/'status.json', json.loads(state.to_json()))
    write_durable(stage/'receipt.json', {'job_id':state.job_id,'status':'cancelled',
        'execution_started':False,'finished_at':state.finished_at,'failure_phase':state.failure_phase,
        'parent_job_id':parent,'parent_cancellation':intent['parent_cancellation']})
    source_parent = stage.parent
    if stage!=destination:
        stage.rename(destination)
    sync_directory(source_parent)
    sync_directory(destination.parent)
    return destination


def cancel_handoff(queue, job, record):
    try:
        commit = json.loads((job/'checkpoint-handoff.json').read_text())
    except FileNotFoundError:
        return
    if (not isinstance(commit,dict) or commit.get('schema')!='gpu-greenroom.checkpoint-handoff.v2'
            or commit.get('job_id')!=job.name or commit.get('status')!='committed'
            or not isinstance(commit.get('next_job_id'),str)
            or not re.fullmatch(r'[A-Za-z0-9_-]+',commit['next_job_id'])):
        raise ValueError('checkpoint handoff identity is unverified')
    for status in ('continuation-staging','pending'):
        successor = queue.queue_dir/status/commit['next_job_id']
        if not successor.exists():
            continue
        raw = (successor/'request.json').read_bytes()
        if (hashlib.sha256(raw).hexdigest()!=commit.get('next_request_sha256')
                or json.loads(raw).get('params',{}).get('continuation_of')!=job.name):
            raise ValueError('checkpoint successor identity changed')
        cancel_successor(queue,successor,job.name,record)


def request(queue, *, job_id, request_digest, expected_status, expected_started_at,
            request_id, requested_by, force=False):
    for name, value in (('job_id', job_id), ('request_id', request_id)):
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
            raise ValueError(f'invalid {name}')
    if (not isinstance(requested_by, str) or not requested_by.strip()
            or not isinstance(request_digest, str) or not re.fullmatch(r'[a-f0-9]{64}', request_digest)
            or expected_status not in {'pending', 'deferred', 'running'} or type(force) is not bool):
        raise ValueError('invalid cancellation identity or action')
    if force and expected_status != 'running':
        raise ValueError('force stop requires a running job')
    body = dict(job_id=job_id, request_digest=request_digest, expected_status=expected_status,
                expected_started_at=expected_started_at, request_id=request_id,
                requested_by=requested_by, force=force)
    with (queue._performance_control(job_id=job_id) if expected_status == 'pending'
          else queue._coordination_lock()):
        directory = queue.queue_dir/'operator-actions'
        directory.mkdir(exist_ok=True)
        receipt_path = directory/f'{request_id}.json'
        if receipt_path.exists():
            previous = json.loads(receipt_path.read_text())
            if previous.get('request') != body:
                raise ValueError('request_id already belongs to a different action')
            if previous.get('phase') != 'completed':
                raise RuntimeError(f'incomplete cancellation: inspect {receipt_path}')
            return previous['result']
        job = queue.queue_dir/expected_status/job_id
        try:
            state = JobState.from_json((job/'status.json').read_text())
            digest = hashlib.sha256((job/'request.json').read_bytes()).hexdigest()
        except FileNotFoundError as error:
            raise ValueError('job changed; refresh before cancelling') from error
        if (state.job_id != job_id or state.status.value != expected_status
                or state.started_at != expected_started_at or digest != request_digest):
            raise ValueError('job changed; refresh before cancelling')
        if expected_status == 'running' and CAPABILITY not in state.worker_capabilities:
            raise ValueError('running worker does not support confirmed cancellation; refresh after worker update')
        if expected_status == 'running' and any(warning.startswith('ownership_unknown:') for warning in state.warnings):
            raise ValueError('job ownership is unresolved; exact recovery is required before further cancellation')
        previous = read_request(job, state)
        if previous and previous['force'] and not force:
            raise ValueError('force stop already requested')
        record = {**body, 'schema': SCHEMA, 'requested_at': time.time(),
                  'receipt_path': str(receipt_path.resolve())}
        result = {'job_id': job_id, 'status': 'cancelling' if expected_status == 'running' else 'cancelled',
                  'force': force, 'receipt_path': str(receipt_path.resolve())}
        receipt = {'schema': SCHEMA, 'phase': 'prepared', 'request': body,
                   'queue_dir': str(queue.queue_dir.resolve()), 'result': result}
        write_durable(receipt_path, receipt)
        write_durable(job/'cancel-request.json', record)
        if expected_status == 'running':
            cancel_handoff(queue, job, record)
        if expected_status != 'running':
            state.status, state.finished_at = JobStatus.CANCELLED, time.time()
            state.failure_phase = 'operator_cancelled'
            write_durable(job/'status.json', json.loads(state.to_json()))
            write_durable(job/'receipt.json', {'job_id': job_id, 'status': 'cancelled',
                'execution_started': False, 'finished_at': state.finished_at,
                'requested_route': json.loads((job/'request.json').read_text()).get('route_identity'),
                'cancellation': record, 'failure_phase': 'operator_cancelled'})
            job.rename(queue.queue_dir/'cancelled'/job_id)
            sync_directory(queue.queue_dir/expected_status)
            sync_directory(queue.queue_dir/'cancelled')
        write_durable(receipt_path, {**receipt, 'phase': 'completed'})
        return result


def wait(queue, job, state, proc, timeout):
    """Only the worker signals its owned child; acceptance is not quiescence."""
    import subprocess
    started = time.monotonic()
    last_heartbeat = started
    heartbeat_interval = float(getattr(queue, '_heartbeat_interval_seconds', 2.0))
    delivered = None
    while proc.poll() is None:
        now_mono = time.monotonic()
        if now_mono - last_heartbeat >= heartbeat_interval:
            if hasattr(queue, '_update_job_heartbeat'):
                queue._update_job_heartbeat(job, state)
            last_heartbeat = now_mono
        record = read_request(job, state)
        desired = signal.SIGKILL if record and record['force'] else signal.SIGTERM
        if record and desired != delivered:
            # Popen has not reaped this live leader, preventing PID reuse here.
            if (queue._process_start_identity(proc.pid) != state.child_start_identity
                    or os.getpgid(proc.pid) != state.child_process_group):
                raise RuntimeError('owned child identity changed before cancellation')
            try:
                os.killpg(state.child_process_group, desired)
            except ProcessLookupError:
                pass
            delivered = desired
            write_durable(job/'cancel-progress.json', {'schema': SCHEMA,
                'status': 'signal-delivered', 'signal': desired, 'at': time.time(),
                'request_id': record['request_id']})
        remaining = None if timeout is None else timeout-(time.monotonic()-started)
        if remaining is not None and remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        wait_slice = min(0.2, max(0.01, heartbeat_interval))
        try:
            return proc.wait(timeout=wait_slice if remaining is None else min(wait_slice, remaining))
        except subprocess.TimeoutExpired:
            continue
    return proc.returncode


class Cancelled(SystemExit):
    """A cooperative safe-point exit: normal finally blocks still run."""

    def __init__(self):
        super().__init__(130)


class Cancellation:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._event = threading.Event()

    @property
    def requested(self):
        # A file-only decision can exit the context before the worker's SIGTERM
        # arrives, restoring the default handler in the middle of cleanup.
        return self._event.is_set()

    def checkpoint(self):
        if self.requested:
            raise Cancelled()

    def wait(self, timeout=None):
        return self._event.wait(timeout)


@contextmanager
def cancellation():
    """Defer managed SIGTERM to checkpoint(); use finally for cleanup/save."""
    stop = Cancellation(os.environ.get('GPU_GREENROOM_CANCEL_REQUEST'))
    previous = None
    if stop.path is not None:
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: stop._event.set())
    try:
        yield stop
    finally:
        if stop.path is not None:
            signal.signal(signal.SIGTERM, previous)
