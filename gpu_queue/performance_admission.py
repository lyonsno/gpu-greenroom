"""Pending performance offers. An answer is not execution ownership."""

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid

from . import dispatch, performance_window
from .models import JobState, JobStatus

CAPABILITY = 'performance-admission.v1'
SCHEMA = 'gpu-greenroom.performance-offer.v1'
OFFER = 'performance-offer.json'


def _matches(value, pattern):
    return isinstance(value, str) and re.fullmatch(pattern, value)


def _time(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def read_offer(path, *, digest=None):
    try:
        offer = json.loads((path / OFFER).read_text())
    except FileNotFoundError:
        return None
    if digest is None:
        _, digest = dispatch.read_request(path / 'request.json')
    if (not isinstance(offer, dict) or offer.get('schema') != SCHEMA
            or offer.get('job_id') != path.name or offer.get('request_digest') != digest
            or not _matches(offer.get('attempt_id'), r'[a-f0-9]{32}')
            or not _time(offer.get('offered_at'))):
        raise ValueError('performance offer identity changed or is unverified')
    decision = offer.get('decision')
    if 'decision' in offer:
        if (not isinstance(decision, dict) or decision.get('action') not in ('start', 'defer', 'cancel')
                or not _matches(decision.get('request_id'), r'[A-Za-z0-9_-]+')
                or not isinstance(decision.get('source'), str) or not decision['source']
                or not _time(decision.get('decided_at')) or decision['decided_at'] < offer['offered_at']):
            raise ValueError('invalid performance offer decision')
        if decision['action'] == 'defer' and (not _time(decision.get('deferred_until'))
                or not _time(decision.get('defer_seconds')) or decision['defer_seconds'] <= 0
                or decision['deferred_until'] != decision['decided_at'] + decision['defer_seconds']):
            raise ValueError('invalid performance reminder deadline')
        if decision['action'] == 'start' and not _matches(decision.get('admission'), r'[a-f0-9]{64}'):
            raise ValueError('invalid performance admission binding')
    return offer


def _binding(root, config):
    def digest(path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            return None
    # Managed claims and external leases both invalidate a prior quiet-window answer.
    fields = (config.get('epoch'), digest(root / 'dispatch-state.json'),
              digest(root / 'leases' / 'current.json'))
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def _offer(path, digest, prior, worker=None):
    if prior:
        history = path / 'performance-offers' / (prior['attempt_id'] + '.json')
        dispatch.atomic_write(history, prior)
    value = {'schema': SCHEMA, 'job_id': path.name, 'request_digest': digest,
             'attempt_id': uuid.uuid4().hex, 'offered_at': time.time()}
    if worker is not None:
        value['worker'] = worker
    dispatch.atomic_write(path / OFFER, value)
    return value


def _cancel_locked(queue, path, offer):
    decision = offer['decision']
    state = JobState.from_json((path / 'status.json').read_text())
    if (state.job_id != path.name or state.started_at is not None
            or state.status not in (JobStatus.PENDING, JobStatus.CANCELLED)):
        raise ValueError('performance cancellation has no unstarted job authority')
    state.status = JobStatus.CANCELLED
    state.finished_at = decision['decided_at']
    state.failure_phase = 'performance_window_operator-confirmation'
    dispatch.atomic_write(path / 'receipt.json', {
        'job_id': state.job_id, 'job_type': state.job_type, 'status': 'cancelled',
        'finished_at': state.finished_at, 'execution_started': False,
        'failure_phase': state.failure_phase, 'performance_offer': offer,
    })
    dispatch.atomic_write(path / 'status.json', json.loads(state.to_json()))
    queue._move_job(path, 'cancelled')


def recover_cancellations_locked(queue):
    for path in (queue.queue_dir / 'pending').iterdir():
        offer = read_offer(path)
        if offer and (offer.get('decision') or {}).get('action') == 'cancel':
            _cancel_locked(queue, path, offer)


def _worker_blocker(path, offer):
    from .queue import GPUQueue
    worker = (offer or {}).get('worker')
    if not isinstance(worker, dict):
        return 'Waiting for a current worker'
    pid, started = worker.get('pid'), worker.get('start')
    if (type(pid) is not int or pid < 1 or not started
            or GPUQueue._process_start_identity(pid) != started):
        return 'Waiting for a current worker'
    if worker.get('blocked'):
        return worker['blocked']
    minimum = worker.get('min_free_bytes')
    if type(minimum) is not int:
        return 'Worker disk headroom requirement unavailable'
    if minimum > 0 and shutil.disk_usage(path).free < minimum:
        return 'Waiting for worker disk headroom'
    return None


def _worker_offer(request, claimant, min_free, job_types):
    from .models import JobRequest
    from .queue import GPUQueue, required_worker_capabilities
    job = JobRequest.from_json(json.dumps(request))
    missing = required_worker_capabilities(job).difference(claimant['capabilities'])
    pid = os.getpid()
    worker = {'pid': pid, 'start': GPUQueue._process_start_identity(pid), 'min_free_bytes': min_free}
    if missing:
        worker['blocked'] = 'Worker lacks ' + ', '.join(sorted(missing))
    elif job.command_argv is None and job.job_type not in job_types:
        worker['blocked'] = 'Worker lacks job type ' + job.job_type
    return worker


def plan(root, config, *, prepare=None):
    """Return runnable jobs and the single measurement eligible for a decision."""
    paths = dispatch.pending_order(root, config)
    if config['schema'] != dispatch.PERFORMANCE_SCHEMA:
        return [(path, None) for path in paths], None
    choices = {}
    measurements = {}
    for path in paths:
        request, digest = dispatch.read_request(path / 'request.json')
        if not request.get('performance_window'):
            choices[path] = None
            continue
        offer = read_offer(path, digest=digest)
        # A reminder keeps its place even if a later measurement qualifies for Quick.
        measurements[path] = (request, digest, offer)
    actionable = None
    if measurements:
        from .job_controls import order
        fifo = sorted(measurements, key=lambda p: (measurements[p][0]['submitted_at'], p))
        path = order(root, fifo, config)[0]
        request, digest, offer = measurements[path]
        decision = offer.get('decision', {}) if offer else {}
        worker = _worker_offer(request, *prepare) if prepare else None
        changed = prepare and (not offer or offer.get('worker') != worker)
        if (decision.get('action') == 'start' and decision['admission'] == _binding(root, config)
                and not changed and not _worker_blocker(path, offer)):
            choices[path] = offer
        elif not decision or decision.get('action') == 'start' or (
                decision.get('action') == 'defer' and decision['deferred_until'] <= time.time()):
            # Test the exact proposed slot without letting the offer affect ordinary fairness.
            proposed = dispatch.pending_order(root, config, eligible=set(choices) | {path})
            if proposed and proposed[0] == path:
                if prepare and (changed or decision):
                    offer = _offer(path, digest, offer, worker)
                if offer and not _worker_blocker(path, offer):
                    actionable = path
    return [(p, choices[p]) for p in dispatch.pending_order(root, config, eligible=choices)], actionable


def ordered(root, config, *, prepare=None):
    return plan(root, config, prepare=prepare)[0]


def can_prompt(root, *, running, paused, lease_blocker, already_open=False):
    """Read-only availability check. Only the worker claims execution."""
    if running or paused or lease_blocker:
        return False
    # An empty worker poll takes flock too. An open dialog follows actual
    # claims, not that transient probe. Start still checks exclusive access.
    if already_open:
        return True
    try:
        with (root / 'gpu.lock').open('rb') as probe:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return True
    except OSError:
        return False


def offer_projection(root, path, config, *, digest):
    offer = read_offer(path, digest=digest)
    if not offer:
        return None
    decision = offer.get('decision') or {}
    state = decision.get('action', 'waiting')
    if state in ('waiting', 'start') and (blocker := _worker_blocker(path, offer)):
        return {'attempt_id': offer['attempt_id'], 'offered_at': offer['offered_at'],
                'status': 'blocked', 'reason': blocker, 'deferred_until': None}
    if state == 'start' and _binding(root, config) != decision['admission']:
        state = 'reconfirming'
    return {'attempt_id': offer['attempt_id'], 'offered_at': offer['offered_at'],
            'status': state, 'deferred_until': decision.get('deferred_until')}


def answer(queue, *, job_id, request_digest, attempt_id, request_id, action, source, defer_minutes=5):
    if (not _matches(job_id, r'[A-Za-z0-9_-]+') or not _matches(attempt_id, r'[a-f0-9]{32}')
            or not _matches(request_id, r'[A-Za-z0-9_-]+') or action not in ('start', 'defer', 'cancel')
            or not isinstance(source, str) or not source):
        raise ValueError('invalid performance offer answer')
    seconds = performance_window.delay_seconds(defer_minutes) if action == 'defer' else None
    root = queue.queue_dir
    with queue._coordination_lock():
        config = dispatch.policy(root)
        if config['schema'] != dispatch.PERFORMANCE_SCHEMA:
            raise ValueError('parked performance admission is not active')
        pending = root / 'pending' / job_id
        paths = [root / state / job_id for state in ('pending', 'running', 'done', 'failed', 'cancelled')]
        found = [path for path in paths if path.is_dir()]
        offer = read_offer(found[0]) if len(found) == 1 else None
        if not offer or offer['attempt_id'] != attempt_id or offer['request_digest'] != request_digest:
            raise ValueError('performance offer changed; refresh')
        previous = offer.get('decision')
        if previous:
            if (previous['request_id'] != request_id or previous['action'] != action
                    or (seconds is not None and previous['defer_seconds'] != seconds)):
                raise ValueError('performance offer already answered; refresh')
            if action == 'cancel' and found[0] == pending:
                _cancel_locked(queue, pending, offer)
            return previous
        if found[0] != pending:
            raise ValueError('performance job is no longer pending')
        state = JobState.from_json((pending / 'status.json').read_text())
        if state.status != JobStatus.PENDING or state.job_id != job_id or state.started_at is not None:
            raise ValueError('pending performance status is unverified')
        now = time.time()
        if now < offer['offered_at']:
            raise ValueError('clock predates the current performance offer')
        decision = {'action': action, 'request_id': request_id, 'source': source, 'decided_at': now}
        if action == 'start':
            if any((root / 'running').iterdir()):
                raise ValueError('GPU busy with another job. The measurement is still queued.')
            if queue.is_paused() or queue._external_execution_blocked_locked():
                raise ValueError('Measurement is not next: queue paused or external holder')
            if blocker := _worker_blocker(pending, offer):
                raise ValueError('Measurement not next: ' + blocker)
            _, actionable = plan(root, config)
            if actionable != pending:
                raise ValueError('Measurement is not next: earlier work has priority. The measurement is still queued.')
            # Never block on flock while holding the short coordination lock.
            probe = queue._try_execution_lock()
            if probe is None:
                raise ValueError('Measurement cannot start now; execution owner is not verified')
            probe.close()
            decision['admission'] = _binding(root, config)
        elif action == 'defer':
            decision.update(defer_seconds=seconds, deferred_until=now + seconds)
        updated = {**offer, 'decision': decision}
        dispatch.atomic_write(pending / OFFER, updated)
        if action == 'cancel':
            _cancel_locked(queue, pending, updated)
        return decision
