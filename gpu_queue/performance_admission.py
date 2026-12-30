"""Pending performance offers. An answer is not execution ownership."""

import hashlib
import json
import math
import re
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


def _offer(path, digest, prior):
    if prior:
        history = path / 'performance-offers' / (prior['attempt_id'] + '.json')
        dispatch.atomic_write(history, prior)
    value = {'schema': SCHEMA, 'job_id': path.name, 'request_digest': digest,
             'attempt_id': uuid.uuid4().hex, 'offered_at': time.time()}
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


def plan(root, config, *, prepare=False):
    """Return runnable jobs and the single measurement eligible for a decision."""
    paths = dispatch.pending_order(root, config)
    if config['schema'] != dispatch.PERFORMANCE_SCHEMA:
        return [(path, None) for path in paths], None
    choices = {}
    measurements = []
    for path in paths:
        request, digest = dispatch.read_request(path / 'request.json')
        if not request.get('performance_window'):
            choices[path] = None
            continue
        offer = read_offer(path, digest=digest)
        # A reminder keeps its place even if a later measurement qualifies for Quick.
        measurements.append((request['submitted_at'], path, digest, offer))
    actionable = None
    if measurements:
        _, path, digest, offer = min(measurements)
        decision = offer.get('decision', {}) if offer else {}
        if decision.get('action') == 'start' and decision['admission'] == _binding(root, config):
            choices[path] = offer
        elif not decision or decision.get('action') == 'start' or (
                decision.get('action') == 'defer' and decision['deferred_until'] <= time.time()):
            # Test the exact proposed slot without letting the offer affect ordinary fairness.
            proposed = dispatch.pending_order(root, config, eligible=set(choices) | {path})
            if proposed and proposed[0] == path:
                actionable = path
                if prepare and (offer is None or decision):
                    _offer(path, digest, offer)
    return [(p, choices[p]) for p in dispatch.pending_order(root, config, eligible=choices)], actionable


def ordered(root, config, *, prepare=False):
    return plan(root, config, prepare=prepare)[0]


def offer_projection(root, path, config, *, digest):
    offer = read_offer(path, digest=digest)
    if not offer:
        return None
    decision = offer.get('decision') or {}
    state = decision.get('action', 'waiting')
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
            running = list((root / 'running').iterdir())
            if queue.is_paused() or len(running) > 1 or queue._external_execution_blocked_locked():
                raise ValueError('Measurement is not next: queue paused or external holder')
            _, actionable = plan(root, config)
            if actionable != pending:
                raise ValueError('Measurement is not next: earlier work has priority. The measurement is still queued.')
            # Never block on flock while holding the short coordination lock.
            if not running:
                probe = queue._try_execution_lock()
                if probe is None:
                    raise ValueError('Measurement cannot start now; execution owner is not verified')
                probe.close()
            else:
                active = JobState.from_json((running[0] / 'status.json').read_text())
                claim = json.loads((root / 'dispatch-state.json').read_text())
                if (active.status != JobStatus.RUNNING or active.job_id != running[0].name
                        or claim.get('job_id') != active.job_id or claim.get('claimed_at') != active.started_at):
                    raise ValueError('Current execution is not verified')
            decision['admission'] = _binding(root, config)
        elif action == 'defer':
            decision.update(defer_seconds=seconds, deferred_until=now + seconds)
        updated = {**offer, 'decision': decision}
        dispatch.atomic_write(pending / OFFER, updated)
        if action == 'cancel':
            _cancel_locked(queue, pending, updated)
        return decision
