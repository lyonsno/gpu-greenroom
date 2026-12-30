"""Receipted console start-gate changes, using the worker's coordination lock."""

import json
import os
from pathlib import Path
import re
import time
import uuid

from . import performance_admission
from .queue import GPUQueue, PAUSE_STATE_SCHEMA


def sync_directory(path: Path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_durable(path: Path, payload: dict):
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def transition(queue: GPUQueue, *, action: str, request_id: str, owner: str, epoch=None, expected_pause=None):
    if action not in {'pause', 'resume'}:
        raise ValueError('only pause and resume are supported')
    if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', request_id):
        raise ValueError('request_id must contain only letters, numbers, underscores and hyphens')
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError('owner is required')
    if action == 'resume' and (not isinstance(epoch, str) or not epoch):
        raise ValueError('resume requires the exact observed pause epoch')
    request = {'action': action, 'request_id': request_id, 'owner': owner, 'epoch': epoch}
    if expected_pause is not None:
        if action != 'resume' or not isinstance(expected_pause, dict):
            raise ValueError('expected_pause must be an observed pause on resume')
        request['expected_pause'] = expected_pause
    with queue._withdrawals_after_unlock() as retired, queue._coordination_lock():
        directory = queue.queue_dir / 'operator-actions'
        directory.mkdir(exist_ok=True)
        sync_directory(queue.queue_dir)
        receipt_path = directory / f'{request_id}.json'
        if receipt_path.exists():
            previous = json.loads(receipt_path.read_text())
            if previous.get('request') != request:
                raise ValueError('request_id already belongs to a different action')
            if previous.get('phase') != 'completed':
                raise RuntimeError(f'incomplete control transition: inspect {receipt_path}')
            return previous['result']
        before = (queue._resume_target_locked(epoch, expected_pause, console=True)
                  if action == 'resume' else queue._read_pause_state_locked())
        effective_epoch = before.get('epoch') if before else (uuid.uuid4().hex if action == 'pause' else epoch)
        result = {
            'action': action, 'owner': owner, 'epoch': effective_epoch,
            'effective_paused': action == 'pause',
            'idempotent': (before is not None) if action == 'pause' else (before is None),
            'previous_pause': before, 'requested_at': time.time(),
            'receipt_path': str(receipt_path.resolve()),
        }
        receipt = {
            'schema': 'gpu-greenroom.operator-action.v1', 'phase': 'prepared',
            'queue_dir': str(queue.queue_dir.resolve()), 'request': request,
            'previous_pause': before, 'result': result,
        }
        # The durable intent survives a crash between marker mutation and completion.
        # An incomplete action is never blindly replayed as successful.
        write_durable(receipt_path, receipt)
        if action == 'pause' and before is None:
            write_durable(queue.pause_path, {
                'schema': PAUSE_STATE_SCHEMA, 'status': 'effective',
                'owner': owner, 'epoch': effective_epoch,
                'contention_class': 'operator-console',
                'queue_dir': str(queue.queue_dir.resolve()),
                'requested_at': result['requested_at'],
                'effective_at': time.time(),
            })
        if action == 'pause':
            retired.extend(queue._retire_paused_starts_locked())
        elif before is not None:
            retired.extend(performance_admission.retire_starts_locked(queue.queue_dir))
            queue.pause_path.unlink()
            sync_directory(queue.queue_dir)
        try:
            ack_at = time.time()
            result['acknowledged_at'] = ack_at
            if action == 'resume':
                if before is not None:
                    started_pause_at = before.get('effective_at') or before.get('requested_at')
                    result['paused_seconds'] = (
                        round(max(0.0, ack_at - float(started_pause_at)), 4)
                        if isinstance(started_pause_at, (int, float))
                        else None
                    )
                else:
                    result['paused_seconds'] = 0.0
            write_durable(receipt_path, {**receipt, 'phase': 'completed'})
        except OSError as error:
            raise OSError(f'action may have applied; receipt incomplete at {receipt_path}: {error}') from error
        if action == 'pause' and before is None:
            queue._emit_event_locked(
                'queue_paused',
                effective_epoch,
                {
                    'owner': owner,
                    'epoch': effective_epoch,
                    'contention_class': 'operator-console',
                    'request_id': request_id,
                    'escalated': False,
                },
            )
        elif action == 'resume' and before is not None:
            queue._emit_event_locked(
                'queue_resumed',
                effective_epoch or 'legacy',
                {
                    'owner': owner,
                    'epoch': effective_epoch,
                    'paused_seconds': result.get('paused_seconds'),
                    'request_id': request_id,
                    'previous_owner': before.get('owner'),
                    'previous_contention_class': before.get('contention_class'),
                },
            )
        return result
