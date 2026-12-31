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

from . import admission, dispatch, performance_window
from .models import JobRequest, JobState, JobStatus

CAPABILITY = 'performance-admission.v1'
SCHEMA = 'gpu-greenroom.performance-offer.v1'
OFFER = 'performance-offer.json'
# A Start must reach a worker within one fresh operator observation.
# This governs only pending permission, never the duration of a job.
DECISION_FRESH_SECONDS = 15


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
            or not _time(offer.get('offered_at'))
            or ('place_at' in offer and not _time(offer['place_at']))):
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


def _offer(path, digest, prior, worker=None, stamp=None, launch=None, *, missed=False):
    if prior:
        history = path / 'performance-offers' / (prior['attempt_id'] + '.json')
        dispatch.atomic_write(history, prior)
    value = {'schema': SCHEMA, 'job_id': path.name, 'request_digest': digest,
             'attempt_id': uuid.uuid4().hex, 'offered_at': time.time()}
    value['place_at'] = prior.get('place_at', prior['offered_at']) if prior else value['offered_at']
    if missed or (prior and prior.get('missed_pickup') and not prior.get('decision')):
        value['missed_pickup'] = True
    if launch is not None:
        value['launch'] = launch
    if worker is not None:
        value['worker'] = worker
    if stamp is not None:
        value['input_stamp'] = stamp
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


def _archive(path, offer):
    history = path / 'performance-offers'
    history.mkdir(exist_ok=True)
    (path / OFFER).rename(history / (offer['attempt_id'] + '.json'))


def release_fence(root):
    # Keep claims fenced until notification has been attempted, without
    # holding the execution or control lock over desktop I/O. A process exit
    # releases the fence, so a dead notifier cannot wedge the queue.
    fence = (root / '.performance-withdrawal.lock').open('a')
    try:
        fcntl.flock(fence, fcntl.LOCK_SH)
        return fence
    except BaseException:
        fence.close()
        raise


def pickup_missed(offer):
    decision = (offer or {}).get('decision', {})
    if decision.get('action') != 'start':
        return False
    return not 0 <= time.time() - decision['decided_at'] < DECISION_FRESH_SECONDS


def release_missed_pickups(queue):
    """A live monitor can release the operator even if the worker stopped polling."""
    with queue._withdrawals_after_unlock() as retired, queue._coordination_lock():
        for path, offer in starts_locked(queue.queue_dir):
            if pickup_missed(offer):
                retired.append(_retire(path, offer))


def _retire(path, offer):
    fence = release_fence(path.parent.parent)
    try:
        if path.parent.name == 'pending' and pickup_missed(offer):
            # Keep the place, not the permission. Only a worker may bind a
            # fresh launch. Retrying in the console need not raise a new popup.
            _offer(path, offer['request_digest'], offer, missed=True)
        else:
            _archive(path, offer)
        return {'job_id': path.name, 'attempt_id': offer['attempt_id']}, fence
    except BaseException:
        fence.close()
        raise


def withdrawing(root):
    try:
        with (root / '.performance-withdrawal.lock').open('rb') as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def starts_locked(root, *, job_id=None):
    for path in (root / 'pending').iterdir():
        if job_id is not None and path.name != job_id:
            continue
        if (path / OFFER).is_file():
            offer = read_offer(path)
            if offer and offer.get('decision', {}).get('action') == 'start':
                yield path, offer


def _window_locked(root):
    # The worker transfers the accepted offer from pending to running, then
    # retires it on settlement. Never infer release from a missing question.
    starts = list(starts_locked(root))
    running = list((root / 'running').iterdir())
    if len(starts) + len(running) > 1:
        raise ValueError('Conflicting execution owners')
    if starts:
        path, offer = starts[0]
        return {'phase': 'pickup', 'job_id': path.name, 'attempt_id': offer['attempt_id']}
    if not running:
        return {'phase': 'idle'}

    path = running[0]
    request = JobRequest.from_json((path / 'request.json').read_text())
    state = JobState.from_json((path / 'status.json').read_text())
    if request.job_id != path.name or state.job_id != path.name or state.status != JobStatus.RUNNING:
        raise ValueError('Running identity changed')
    if any(warning.startswith('ownership_unknown:') for warning in state.warnings):
        raise ValueError('Running process ownership unresolved')
    offer = read_offer(path)
    receipt = path / 'performance-window.json'
    if request.performance_window is None:
        if offer or receipt.exists():
            raise ValueError('Unexpected performance claim')
        return {'phase': 'idle'}
    if offer and offer.get('decision', {}).get('action') != 'start':
        raise ValueError('Running measurement has no accepted Start')
    if not offer and dispatch.policy(root)['schema'] == dispatch.PERFORMANCE_SCHEMA:
        raise ValueError('Running measurement has no worker offer')

    # The runner writes execution timing, not release. Even a completed
    # command remains in the window through process-group cleanup.
    if offer and not receipt.exists():
        return {'phase': 'starting', 'job_id': path.name, 'attempt_id': offer['attempt_id']}
    report = performance_window.read_receipt(receipt, request)
    if offer and (report.get('decision_protocol') != 'parked.v1'
                  or report.get('attempt_id') != offer['attempt_id']):
        raise ValueError('Measurement attempt changed')
    phase = {'waiting': 'starting' if offer else 'confirming', 'confirmed': 'starting',
             'running': 'measuring'}.get(report['status'], 'settling')
    return {'phase': phase, 'job_id': path.name, 'attempt_id': report.get('attempt_id')}


def measurement_window(root):
    """One filter-independent observation of the worker's ownership records."""
    try:
        with (root / 'coordination.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            return {**_window_locked(root), 'observed_at': time.time()}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {'phase': 'unverified', 'error': str(error), 'observed_at': time.time()}


def retire_starts_locked(root):
    for path, offer in starts_locked(root):
        yield _retire(path, offer)


def retire_displaced_locked(root, starts):
    """Before releasing a control edit, consume any displaced permission once."""
    from .job_controls import order
    config = dispatch.policy(root)
    for path, offer in starts:
        cancelled = root / 'cancelled' / path.name
        if cancelled.is_dir() and not path.exists():
            yield _retire(cancelled, offer)
        elif not order(root, [path], config) or offer['decision']['admission'] != _binding(root, config):
            yield _retire(path, offer)


def withdraw_worker(queue):
    """Retire this issuer's open questions and Starts, but keep reminders."""
    from .queue import GPUQueue
    pid = os.getpid()
    identity = GPUQueue._process_start_identity(pid)
    with queue._withdrawals_after_unlock() as retired, queue._coordination_lock():
        for path in (queue.queue_dir / 'pending').iterdir():
            if not (path / OFFER).is_file():
                continue
            offer = read_offer(path)
            worker = (offer or {}).get('worker') or {}
            if not identity or worker.get('pid') != pid or worker.get('start') != identity:
                continue
            action = offer.get('decision', {}).get('action')
            if action == 'start':
                retired.append(_retire(path, offer))
            elif action is None:
                # Preserve ordering only. No issuer, launch or usable button.
                _offer(path, offer['request_digest'], offer)


def retire_unavailable_locked(root):
    for path, offer in starts_locked(root):
        if _worker_blocker(path, offer):
            yield _retire(path, offer)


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
    if not isinstance(offer.get('launch'), dict):
        return 'Waiting for worker launch validation'
    if (offer.get('decision') or {}).get('action') == 'start':
        if pickup_missed(offer):
            return 'Worker did not claim Start within the confirmation window'
        # Preserve the decision through the worker's final content check.
        # A metadata change alone doesn't prove the input changed.
        return None
    try:
        admission.check_launch(path, offer['launch'])
        if admission.input_stamp(path) != offer.get('input_stamp'):
            return 'Waiting for worker input validation'
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return 'Waiting for worker input validation'
    return None


def check_measurement_type(job_type):
    from .external_admission import JOB_TYPE
    if job_type == JOB_TYPE:
        raise ValueError(f'{JOB_TYPE} belongs to the lease client, not a worker measurement')


def _worker_offer(job, claimant, min_free, job_types):
    from .queue import GPUQueue, required_worker_capabilities
    missing = required_worker_capabilities(job).difference(claimant['capabilities'])
    pid = os.getpid()
    worker = {'pid': pid, 'start': GPUQueue._process_start_identity(pid), 'min_free_bytes': min_free}
    if missing:
        worker['blocked'] = 'Worker lacks ' + ', '.join(sorted(missing))
    elif job.command_argv is None and job.job_type not in job_types:
        worker['blocked'] = 'Worker lacks job type ' + job.job_type
    return worker


def _next(root, config):
    """Pick one question. An offer owns its place through reminder and Start."""
    from .job_controls import order

    ordinary = set()
    candidates = {}
    for path in dispatch.pending_order(root, config):
        request, digest = dispatch.read_request(path / 'request.json')
        if not request.get('performance_window'):
            ordinary.add(path)
            continue
        candidates[path] = (request, digest, read_offer(path, digest=digest))

    runnable = [(p, None) for p in dispatch.pending_order(root, config, eligible=ordinary)]
    if not candidates:
        return runnable, None

    def rank(path):
        item = candidates[path][2]
        if item:
            return (0, item.get('place_at', item['offered_at']), path.name)
        # Stable sort preserves effective dispatch order, including Quick.
        return (1,)

    # Only deliberate operator placement can move ahead of an existing
    # question. Even placement cannot take a slot already granted to Start.
    starts = [p for p, (_, _, item) in candidates.items()
              if item and item.get('decision', {}).get('action') == 'start']
    path = min(starts, key=rank) if starts else order(root, sorted(candidates, key=rank), config)[0]
    request, digest, offer = candidates[path]
    decision = (offer or {}).get('decision', {})
    if decision.get('action') != 'start':
        if decision.get('action') == 'cancel' or decision.get('deferred_until', 0) > time.time():
            return runnable, None
        # Would this measurement actually win the next dispatch?
        order_now = dispatch.pending_order(root, config, eligible=ordinary | {path})
        if not order_now or order_now[0] != path:
            return runnable, None
    return runnable, (path, JobRequest.from_json(json.dumps(request)), digest, offer)


def plan(root, config):
    """Read-only view shared by the monitor, native prompt and lease clients."""
    if config['schema'] != dispatch.PERFORMANCE_SCHEMA:
        return [(path, None) for path in dispatch.pending_order(root, config)], None
    runnable, slot = _next(root, config)
    if not slot:
        return runnable, None
    path, job, _, offer = slot
    from .external_admission import JOB_TYPE
    if job.job_type == JOB_TYPE:
        return runnable, None
    if offer and offer.get('decision', {}).get('action') == 'start':
        # Read paths cannot release a Start, even if its issuer has died.
        return [(path, offer), *runnable], None
    if not offer or _worker_blocker(path, offer) or withdrawing(root):
        return runnable, None
    return runnable, path


def ordered(root, config):
    return plan(root, config)[0]


def _validated_launch(path, job, job_types, expected=None):
    try:
        launch = admission.resolve_launch(job, job_types)
        binding = admission.launch_binding(path, job, job_types, launch)
        if expected is not None and binding != expected:
            raise ValueError('command changed after performance confirmation')
        return binding, launch
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        raise admission.InvalidPendingInput(path, job, error) from error


def advance_locked(root, config, claimant, min_free, job_types, retired):
    """Only the worker, holding both locks, creates or consumes an offer."""
    ordinary, slot = _next(root, config)
    if not slot:
        return ordinary, None
    path, job, digest, offer = slot
    try:
        check_measurement_type(job.job_type)
    except ValueError as error:
        raise admission.InvalidPendingInput(path, job, error) from error
    worker = _worker_offer(job, claimant, min_free, job_types)
    issuer = (offer or {}).get('worker')
    decision = (offer or {}).get('decision', {})
    accepted = decision.get('action') == 'start'
    if accepted:
        if pickup_missed(offer):
            retired.append(_retire(path, offer))
            return [], None
        # Never silently renew permission for a different worker definition,
        # a retired issuer or a superseded quiet window.
        if (decision['admission'] != _binding(root, config) or _worker_blocker(path, offer)
                or (issuer['pid'] == worker['pid'] and worker != issuer)):
            retired.append(_retire(path, offer))
            # Preserve a missed pickup recorded during the issuer check.
            # An archived attempt with no replacement still needs normal
            # input validation below before offering a different worker.
            offer = read_offer(path, digest=digest)
            if offer is not None:
                return [], None
            ordinary = []
        elif worker.get('blocked'):
            return [], None
        else:
            admission.assert_pending(path, job)
            _, launch = _validated_launch(path, job, job_types, offer['launch'])
            return [(path, offer), *ordinary], launch

    current = offer and not decision and not _worker_blocker(path, offer)
    if current and issuer['pid'] != worker['pid']:
        return ordinary, None
    if worker.get('blocked'):
        if worker != issuer or decision:
            _offer(path, digest, offer, worker)
        return ordinary, None

    binding, _ = _validated_launch(path, job, job_types)
    if current and worker == issuer and binding == offer['launch']:
        return ordinary, None
    stamp = admission.assert_pending(path, job)
    if offer and not decision and worker == issuer and binding == offer.get('launch'):
        # A metadata-only change does not require another prompt.
        dispatch.atomic_write(path / OFFER, {**offer, 'input_stamp':stamp})
    else:
        _offer(path, digest, offer, worker, stamp, binding)
    return ordinary, None


def can_prompt(root, *, running, paused, lease_blocker, already_open=False):
    """Read-only availability check. Only the worker claims execution."""
    if running or paused or lease_blocker or withdrawing(root):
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
    missed = state == 'waiting' and offer.get('missed_pickup') is True
    if state in ('waiting', 'start') and (blocker := _worker_blocker(path, offer)):
        return {'attempt_id': offer['attempt_id'], 'offered_at': offer['offered_at'],
                'status': 'blocked', 'reason': blocker, 'deferred_until': None,
                'missed_pickup': missed, 'pickup_due': pickup_missed(offer)}
    if state == 'start' and _binding(root, config) != decision['admission']:
        state = 'reconfirming'
    return {'attempt_id': offer['attempt_id'], 'offered_at': offer['offered_at'],
            'runtime_probe': 'probe_executable' in offer.get('launch', {}),
            'missed_pickup': missed,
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
            stamp = admission.assert_pending(pending, JobRequest.from_json((pending / 'request.json').read_text()))
            if offer.get('launch'):
                admission.check_launch(pending, offer['launch'])
            if stamp != offer.get('input_stamp'):
                offer = {**offer, 'input_stamp': stamp}
                dispatch.atomic_write(pending / OFFER, offer)
            if blocker := _worker_blocker(pending, offer):
                raise ValueError('Measurement not next: ' + blocker)
        _, actionable = plan(root, config)
        if actionable != pending:
            raise ValueError('Measurement is not next: earlier work has priority. The measurement is still queued.')
        if action == 'start':
            # Never block on flock while holding the short coordination lock.
            probe = queue._try_execution_lock()
            if probe is None:
                raise ValueError('Measurement cannot start now; execution owner is not verified')
            probe.close()
            decision['admission'] = _binding(root, config)
            # Validation time isn't time the worker had to receive this answer.
            decision['decided_at'] = time.time()
        elif action == 'defer':
            decision.update(defer_seconds=seconds, deferred_until=now + seconds)
        updated = {**offer, 'decision': decision}
        dispatch.atomic_write(pending / OFFER, updated)
        if action == 'cancel':
            _cancel_locked(queue, pending, updated)
        return decision
